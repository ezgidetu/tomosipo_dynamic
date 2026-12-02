import queue
import threading
from typing import Union

import astra
import numpy as np
import tomosipo
import torch
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data

import tomosipo_dynamic as tsd
from tomosipo_dynamic.DynamicData import is_dynamic_data


# ASTRA's object registry (linking, creating, deleting) was not thread-safe.
_ASTRA_REG_LOCK = threading.Lock()
# Headroom for what ASTRA allocates besides its copy of the input,
# about 25 MiB measured on ASTRA 2.5.0.
_ASTRA_MARGIN = 64 * 2**20

def _room_for_astra(dev, in_numel):
    """True if device dev has room for ASTRA's float32 copy of an input of
    in_numel elements. ASTRA 2.5 does not raise when that allocation fails,
    it returns a wrong result, so the room is checked before the call."""
    need = in_numel * 4 + _ASTRA_MARGIN
    if torch.cuda.mem_get_info(dev)[0] < need:
        torch.cuda.empty_cache()   # ASTRA cannot use memory that PyTorch keeps cached
    return torch.cuda.mem_get_info(dev)[0] >= need


class _TiledHostBuffers:
    """Reused host (CPU) buffers for one input frame and one output frame,
    used when a frame is too large to be projected on the GPU in one piece.
    ASTRA then reads the input from host memory and writes the output back,
    moving the data to and from the GPU in slabs.

    The buffers are pinned with cudaHostRegister when possible, so the GPU
    copies them directly, several times faster. Pinning is portable, valid
    for every GPU.  If it fails, the buffers still work though now slower.

    torch's pin_memory=True is not used because torch keeps freed pinned
    memory cached, which for a large frame can hold several GB. release()
    unpins the buffers immediately."""

    def __init__(self, in_shape, out_shape):
        self.inp = torch.empty(in_shape, dtype=torch.float32)
        self.out = torch.empty(out_shape, dtype=torch.float32)

        # Pin each buffer in place. Track the buffers that were pinned successfully, 
        # so that they can be unpinned.
        self._pinned = []
        cudart = torch.cuda.cudart()
        for buf in (self.inp, self.out):
            num_bytes = buf.numel() * buf.element_size()
            status = cudart.cudaHostRegister(buf.data_ptr(), num_bytes, 1) #portable
            if status == cudart.cudaError.success:
                self._pinned.append(buf)

    def release(self):
        """Unpin the buffers."""
        cudart = torch.cuda.cudart()
        for buf in self._pinned:
            cudart.cudaHostUnregister(buf.data_ptr())
        self._pinned = []

    def __del__(self):
        """Unpin when the object is garbage collected without release()."""
        self.release()

class _FrameBuffers:
    """The buffers one worker thread uses to project frames on its GPU.

    There are self.depth = {1, 2} many buffers. Buffer b is entry b of every list
    below, everything one frame needs on its way through the GPU. With 2
    buffers the worker can upload the next frame into one buffer and download
    the previous result from it while the frame in the other buffer is being
    projected (double buffering).

    For buffer b
        in_gpu[b], out_gpu[b]      the input and output frame in GPU memory
        in_host[b], out_host[b]    host copies used for the transfers, pinned
                                   when possible so the copies can run in the
                                   background
        uploaded[b]                CUDA event, done once in_gpu[b] holds the
                                   input frame
        downloaded[b]              CUDA event, done once out_host[b] holds the
                                   output frame
    """

    def __init__(self, depth, in_gpu, out_gpu, in_host, out_host):
        self.depth = depth
        self.label = 'double' if depth == 2 else 'single'
        self.in_gpu = in_gpu
        self.out_gpu = out_gpu
        self.in_host = in_host
        self.out_host = out_host
        self.uploaded = [torch.cuda.Event() for _ in range(depth)]
        self.downloaded = [torch.cuda.Event() for _ in range(depth)]


def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)


def dynamicoperator(time_stacked_volume_geometry,
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1,
                    additive=False,
                    devices=None):
    """Create a dynamic tomographic operator as a block of tomographic operators.

    A(X) and A.T(Y) return the same kind as their input.  A tensor or array
    comes back as a tensor or array on the input's device, and a DynamicData
    gives a DynamicData. With callback=fn every output frame goes to
    fn(t, frame) on the host and None is returned. With out, out is filled
    and returned. 

    devices: int, list of ints, or None.
        None or one int runs on a single GPU. A frame that does not fit
        is tiled by ASTRA from host memory. A stacked sequence already on the 
        GPU raises MemoryError instead. A list distributes whole frames across 
        the GPUs, one thread per GPU (see _project_multi_gpu). tsd_algorithms also reads 
        this list to place its frames.
    additive: bool.
        If True, results are added to the out buffer instead of overwriting
        it. Without an out buffer the result is the same as with False.
    """
    if time_stacked_volume_geometry.num_bins != scan_geometry.num_bins:
        raise ValueError("Volume geometry num_bins does not match scan geometry num_bins.")
    return DynamicOperator(
        time_stacked_volume_geometry=time_stacked_volume_geometry,
        scan_geometry=scan_geometry,
        voxel_supersampling=voxel_supersampling,
        detector_supersampling=detector_supersampling,
        additive=additive,
        devices=devices,
    )


class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.

    With several devices, _project_multi_gpu distributes whole frames across them, one
    worker thread per device.  With one device, frames are projected one after
    another in the calling thread.  tsd_algorithms runs on several GPUs with
    one process per GPU, and each process builds its own single-device copy
    of this operator, so no threads are started inside those processes.
    """

    def __init__(self, time_stacked_volume_geometry, scan_geometry,
                 voxel_supersampling=1, detector_supersampling=1, additive=False,
                 devices=None):
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry
        self.voxel_supersampling = voxel_supersampling
        self.detector_supersampling = detector_supersampling
        self.additive = additive
        self.astra_compat_operators = {}

        # Normalise device list
        if devices is None:
            self._devices = [0]
        elif isinstance(devices, int):
            self._devices = [devices]
        else:
            self._devices = list(devices)

        self._device = torch.device(f'cuda:{self._devices[0]}')

        self._frame_device = None # a list of devices indexed by frame. When None, frames are dealt in round-robin order.

        self._transpose = DynamicBackprojectionOperator(self)

    def get_init_args(self):
        """Return the arguments that rebuild this operator in another process.

        A worker process calls dynamicoperator(**A.get_init_args(),
        devices=[device_id]) to build its own copy on its own GPU. Only the
        geometries and settings are returned, never the ASTRA projectors,
        which belong to this process's GPUs and cannot be pickled.
        """
        return {
            'time_stacked_volume_geometry': self.time_stacked_volume_geometry,
            'scan_geometry': self.scan_geometry,
            'voxel_supersampling': self.voxel_supersampling,
            'detector_supersampling': self.detector_supersampling,
            'additive': self.additive,
        }

    def rebin(self, bin_size=None, *, num_bins=None, interleaved=False, drop_last=False):
        """Rebin the underlying scan geometry in place and keep the operator consistent.

        Forwards to ScanGeometry.rebin (same signature), matches the volume
        geometry's bin count to the new binning, and drops the cached per-frame
        ASTRA projectors, which were built for the old angle grouping.

        Measurements stored as the raw view stream follow the new bins
        automatically. This holds for a 3D array of shape (rows, projections, cols) 
        and for a DynamicData made from one over this scan geometry. Data already grouped 
        as (frames, rows, projections, cols) keep the binning they were made with.
        """
        self.scan_geometry.rebin(bin_size, num_bins=num_bins, interleaved=interleaved,
                                 drop_last=drop_last)
        self.time_stacked_volume_geometry.rebin(self.scan_geometry.num_bins)
        self.astra_compat_operators = {}
        self._frame_device = None      

    def _get_operator(self, i):
        """Return the projector for frame i, building it on first use.

        Building registers a projector in ASTRA's object registry, 
        which is not thread-safe, so _project_multi_gpu builds every frame's 
        projector serially before its threads start.
        """
        if i not in self.astra_compat_operators:
            with torch.cuda.device(self._device_id(i)):
                self.astra_compat_operators[i] = tomosipo.operator(
                    self.time_stacked_volume_geometry[i],
                    self.scan_geometry[i],
                    self.voxel_supersampling,
                    self.detector_supersampling,
                    self.additive,
                )
        return self.astra_compat_operators[i]

    def _fp(self, volume, out=None, callback=None):
        return self._project(volume, adjoint=False, out=out, callback=callback)

    def _bp(self, projection, out=None, callback=None):
        return self._project(projection, adjoint=True, out=out, callback=callback)

    def _project(self, data, adjoint, out=None, callback=None):
        """Project data and return the result in the same type as the input.

        With callback, every output frame is sent to callback(t, frame) on the
        host and None is returned. With out, out is filled and returned.
        Otherwise a DynamicData gives a DynamicData, and a tensor or array
        gives a tensor or array on the same device. 
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")
        out_geom = self.time_stacked_volume_geometry if adjoint else self.scan_geometry

        if len(self._devices) > 1:
            result = self._project_multi_gpu(data, adjoint=adjoint, out=out, callback=callback)
            if callback is not None or out is not None:
                return result            # None, or the filled out buffer
            # deliver in the input's type (_project_multi_gpu collects a host tensor)
            if is_dynamic_data(data):
                return tsd.dynamic_data(out_geom, frame_fn=lambda t: result[t])
            if isinstance(data, np.ndarray):
                return result.numpy()
            if isinstance(data, torch.Tensor) and data.is_cuda:
                return result.to(data.device)
            return result

        # --- single-GPU ---
        if callback is not None:
            frame_fn = self._project_single_gpu(data, adjoint)
            for t in range(self.num_bins):
                callback(t, frame_fn(t).detach().to('cpu', copy=True))   # the callback owns its frame
            return None

        if is_dynamic_data(data):
            frame_fn = self._project_single_gpu(data, adjoint)
            if out is not None:
                for t in range(self.num_bins):
                    fr = frame_fn(t)
                    if isinstance(out, torch.Tensor):
                        out[t].copy_(fr)
                    else:
                        out[t] = fr.detach().cpu().numpy()
                return out
            return tsd.dynamic_data(out_geom, frame_fn=frame_fn)

        return self._project_materialized(data, out, adjoint)

    def _project_single_gpu(self, data, adjoint):
        """Return a frame_fn producing per-frame results on this operator's
        device, for a materialized or DynamicData input. The result buffer is
        reused between frames, so callers must copy before the next call
        If the first frame's buffers and ASTRA's texture copy of it do not fit 
        on the device, every frame is instead projected out of core and 
        returned in a reused host buffer."""
        
        dev = self._device
        op0 = self._get_operator(0)
        in_shape  = tuple(op0.range_shape  if adjoint else op0.domain_shape)
        out_shape = tuple(op0.domain_shape if adjoint else op0.range_shape)

        dyn = is_dynamic_data(data)
        if not dyn:
            data = self._coerce_range_shape(data) if adjoint else self._coerce_domain_shape(data)

        staged = None        # GPU copy of an input frame that arrives on the host
        out_buf = None       # GPU output frame
        stage = None         # host buffers of the tiled path
        resident = None      # True if frames fit on the GPU, decided at the first frame
        self.last_paths = paths = {}       # {t: (device, 'resident' or 'tiled')}

        def as_tensor(f):
            return f if isinstance(f, torch.Tensor) else torch.as_tensor(np.asarray(f, dtype=np.float32))

        def frame_fn(i):
            nonlocal staged, out_buf, stage, resident
            f = data.frame_at(i) if dyn else data[i]
            on_gpu = isinstance(f, torch.Tensor) and f.is_cuda
            # First frame: allocate the GPU buffers and check that ASTRA still fits.
            if resident is None:
                try:
                    out_buf = torch.empty(out_shape, device=dev, dtype=torch.float32)
                    if not on_gpu:
                        staged = torch.empty(in_shape, device=dev, dtype=torch.float32)
                    resident = _room_for_astra(dev, int(np.prod(in_shape)))
                except torch.cuda.OutOfMemoryError:
                    resident = False
                if not resident:
                    staged = out_buf = None        # free the GPU buffers
                    torch.cuda.empty_cache()

            # Tiled: the frame stays in host memory and ASTRA tiles it.
            if not resident:
                if stage is None:
                    stage = _TiledHostBuffers(in_shape, out_shape)
                stage.inp.copy_(as_tensor(f))
                self._project_tiled(i, stage.inp, stage.out, adjoint, self._devices[0])
                paths[i] = (self._devices[0], 'tiled')
                return stage.out

            # Resident: the frame is projected from GPU memory.
            if on_gpu:
                f = f.contiguous()
            else:
                if staged is None:
                    staged = torch.empty(in_shape, device=dev, dtype=torch.float32)
                staged.copy_(as_tensor(f))
                f = staged
            if self.additive:
                out_buf.zero_()                    # every frame starts from zero
            op = self._get_operator(i)
            if adjoint:
                op._bp(f, out_buf)
            else:
                op._fp(f, out_buf)
            paths[i] = (self._devices[0], 'resident')
            return out_buf

        return frame_fn
    
    def _project_materialized(self, data, out, adjoint):
        """Project a stacked movie frame by frame through tomosipo links, on the
        host or on the device that holds it."""
        if adjoint:
            data, src_geom, dst_geom = self._coerce_range_shape(data), self.scan_geometry, self.time_stacked_volume_geometry
        else:
            data, src_geom, dst_geom = self._coerce_domain_shape(data), self.time_stacked_volume_geometry, self.scan_geometry
        src = _to_link(src_geom, data)
        if out is not None:
            dst = _to_link(dst_geom, out)
            if dst.data is not out:
                raise ValueError("out must be a C-contiguous float32 array or tensor of the output shape.")            
        else:
            dst = src.new_empty(self.domain_shape if adjoint else self.range_shape)
            if self.additive:
                dst.data[:] = 0   

        op0 = self._get_operator(0)
        self._check_room_on_gpu(src.data, int(np.prod(op0.range_shape if adjoint else op0.domain_shape)))
        project = direct_bp if adjoint else direct_fp
        for i in range(self.num_bins):
            s_i, d_i = src.data[i, ...], dst.data[i, ...]
            if isinstance(s_i, torch.Tensor) and not s_i.is_contiguous():
                s_i = s_i.contiguous()
            vol, sino = (d_i, s_i) if adjoint else (s_i, d_i)
            project(self._get_operator(i).astra_projector,
                    tomosipo.link(self.time_stacked_volume_geometry[i], vol),
                    tomosipo.link(self.scan_geometry[i], sino), additive=self.additive)
        return dst.data

    def _check_room_on_gpu(self, data, frame_numel):
        """Before projecting a movie that is stored on a GPU, check that ASTRA
        has room to work next to it.

        Such a movie is projected on its own GPU, frame by frame. For every
        frame ASTRA needs one extra copy of the input frame (frame_numel
        float32 values) in GPU memory.  If that copy does not fit, ASTRA 2.5
        returns a wrong result without an error, so a MemoryError is raised
        instead.

        No fallback is tried, because tiling also needs free GPU memory and
        the movie itself already fills the device.  A movie on the host needs
        no check, since ASTRA then moves frames that do not fit to the GPU in
        slabs by itself."""
        if not (isinstance(data, torch.Tensor) and data.is_cuda):
            return                                  # host data, nothing to check
        if _room_for_astra(data.device, frame_numel):
            return
        frame_mib = frame_numel * 4 / 2**20
        raise MemoryError(
            f"Not enough free memory on {data.device} for ASTRA's {frame_mib:.0f} MiB "
            f"copy of one frame next to the movie. Pass the movie on the host, or as "
            f"a DynamicData, so that frames that do not fit are projected out of core.")


    def _project_tiled(self, t, src, dst, adjoint, dev_id):
        """Project frame t on GPU dev_id while the data stays in host memory.

        This is the path for a frame that does not fit on the GPU. ASTRA
        moves the host data to the GPU in z-slabs (tiles), projects each slab
        and writes the result back to host memory.

        src and dst are contiguous float32 host tensors. They are linked into
        ASTRA, so ASTRA writes the result straight into dst.

        Worker threads for different GPUs may call this at the same time.
        Each call chooses its GPU through the GPUindex option, so the
        projections run in parallel.  Only the calls that change ASTRA's
        object registry (link, create, delete) are serialised trhoguh _ASTRA_REG_LOCK."""

        op = self._get_operator(t)
        vol, sino = (dst, src) if adjoint else (src, dst)
        with _ASTRA_REG_LOCK:
            vid = astra.data3d.link('-vol', op.astra_compat_vg.to_astra(), vol)
            sid = astra.data3d.link('-proj3d', op.astra_compat_pg.to_astra(), sino)
            if adjoint:
                cfg = astra.astra_dict('BP3D_CUDA')
                cfg['ReconstructionDataId'] = vid
            else:
                cfg = astra.astra_dict('FP3D_CUDA')
                cfg['VolumeDataId'] = vid
            cfg['ProjectionDataId'] = sid

            # Workaround! ASTRA 2.5.0 FP3D_CUDA and BP3D_CUDA ignore supersampling
            # given as an algorithm option, e.g., cfg['option'] = {'DetectorSuperSampling': 2}. 
            # We pass the frame's projector, which stores the supersampling, so it keeps the 
            # tiled path equal to the normal path. (TODO: Revisit once fixed in ASTRA.)
            cfg['ProjectorId'] = op.astra_projector
            cfg['option'] = {'GPUindex': dev_id}
            alg = astra.algorithm.create(cfg)
        astra.algorithm.run(alg)                      # the tiling, outside the lock
        with _ASTRA_REG_LOCK:
            astra.algorithm.delete(alg)
            astra.data3d.delete([vid, sid])           # unlinks, the tensors stay

    def _project_multi_gpu(self, data, adjoint=False, callback=None, out=None):
        """Project a whole movie with several GPUs at the same time.

        How the work is shared
            Every frame is projected independently of the others, so the frames
            can be handed out to the GPUs one by one.  All frame indices go into
            one shared queue.  One worker thread per GPU repeatedly takes the next
            index from the queue, projects that frame on its GPU and delivers the
            result.  A faster GPU simply takes more frames.

        Why threads and not processes
            ASTRA releases Python's global interpreter lock while it projects, so
            threads on different GPUs really run at the same time.  Each
            projection runs on the GPU that holds its data, not on a process wide
            current GPU, so one process can drive all GPUs.  ASTRA's own multi-GPU
            mode, which splits a single frame across GPUs, is not used.

        Input and output
            data is a stacked movie (array or tensor) or a DynamicData.  With
            callback, callback(t, frame) receives every output frame as its own
            host tensor and nothing is returned, so the output movie is never held
            in memory at once.  Otherwise the frames are collected into one host
            tensor, which is returned, or copied into out.

        self.last_paths records the GPU and the path that projected each frame,
        as {t: (device, 'double' or 'single' or 'tiled')}.
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")

        num_frames = self.num_bins

        # Build every frame's projector now, in this thread.  Building them inside
        # the worker threads would let several threads write to the same
        # dictionary at once.  The workers only read it.
        for t in range(num_frames):
            self._get_operator(t)

        # All frames have the same shapes, so frame 0 describes them all.
        op0 = self._get_operator(0)
        if adjoint:
            in_shape, out_shape = tuple(op0.range_shape), tuple(op0.domain_shape)
        else:
            in_shape, out_shape = tuple(op0.domain_shape), tuple(op0.range_shape)
        in_numel = int(np.prod(in_shape))

        # A stacked movie is brought to the (T, ...) layout once, here.
        is_dynamic = is_dynamic_data(data)
        if not is_dynamic:
            if adjoint:
                data = self._coerce_range_shape(data)
            else:
                data = self._coerce_domain_shape(data)

        # Where the results go.  Without a callback they are collected into one
        # host tensor for the whole output movie.
        collect = callback is None
        result = torch.empty((num_frames,) + out_shape, dtype=torch.float32) if collect else None
        callback_lock = threading.Lock()       # the callback is called by one thread at a time

        # The shared work queue holds every frame index once.
        frame_queue = queue.Queue()
        for t in range(num_frames):
            frame_queue.put(t)

        errors = []                            # messages of worker threads that failed
        self.last_paths = paths = {}

        def frame_of(t):
            """Input frame t as a float32 tensor, on the host or a GPU."""
            frame = data.frame_at(t) if is_dynamic else data[t]
            if not isinstance(frame, torch.Tensor):
                frame = torch.as_tensor(np.asarray(frame, dtype=np.float32))
            return frame

        def next_frame():
            """Take the next frame index from the shared queue, None when it is empty."""
            try:
                return frame_queue.get_nowait()
            except queue.Empty:
                return None

        def deliver(t, host_frame, dev_id, path):
            """Hand output frame t, held in host memory, to its destination."""
            if collect:
                result[t].copy_(host_frame)    # every frame has its own row, no lock needed
            else:
                frame = host_frame.clone()     # the callback gets its own copy
                with callback_lock:
                    callback(t, frame)
            paths[t] = (dev_id, path)

        def worker(dev_id):
            """Project frames on GPU dev_id until the shared queue is empty.

            The worker picks one of three paths once, at the start, from how much
            fits on its GPU next to ASTRA's working copy of one input frame
                double  two buffers, transfers overlap with the projection
                single  one buffer, upload, project and download one after another
                tiled   not even one frame fits, ASTRA projects from host memory
            """
            device = torch.device(f'cuda:{dev_id}')
            # Copies between host and GPU run on their own CUDA stream, so they can
            # run while ASTRA projects.
            copy_stream = torch.cuda.Stream(device=device)
            current = None                     # frame being projected, for the error message

            def allocate(depth):
                """Set up depth buffers on this GPU, or return None if they do not
                fit next to ASTRA's working copy of one input frame."""
                try:
                    in_gpu = [torch.empty(in_shape, device=device, dtype=torch.float32) for _ in range(depth)]
                    out_gpu = [torch.empty(out_shape, device=device, dtype=torch.float32) for _ in range(depth)]
                    fits = _room_for_astra(device, in_numel)
                except torch.cuda.OutOfMemoryError:
                    fits = False
                if not fits:
                    in_gpu = out_gpu = None    # free what was allocated
                    torch.cuda.empty_cache()
                    return None
                try:
                    in_host = [torch.empty(in_shape, dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                    out_host = [torch.empty(out_shape, dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                except Exception:              # pinning can fail, ordinary memory still works
                    in_host = [torch.empty(in_shape, dtype=torch.float32) for _ in range(depth)]
                    out_host = [torch.empty(out_shape, dtype=torch.float32) for _ in range(depth)]
                return _FrameBuffers(depth, in_gpu, out_gpu, in_host, out_host)

            def upload(buf, b, t):
                """Start copying input frame t into buffer b on the GPU, without waiting."""
                buf.in_host[b].copy_(frame_of(t))
                with torch.cuda.stream(copy_stream):
                    buf.in_gpu[b].copy_(buf.in_host[b], non_blocking=True)
                buf.uploaded[b].record(copy_stream)

            def project(buf, b, t):
                """Project the frame in buffer b, then start downloading the result."""
                nonlocal current
                current = t
                op = self._get_operator(t)
                if self.additive:
                    buf.out_gpu[b].zero_()     # every frame starts from zero
                if adjoint:
                    op._bp(buf.in_gpu[b], buf.out_gpu[b])
                else:
                    op._fp(buf.in_gpu[b], buf.out_gpu[b])
                # The projection call returns once it is finished, so the download
                # can start now and run during the next projection.
                with torch.cuda.stream(copy_stream):
                    buf.out_host[b].copy_(buf.out_gpu[b], non_blocking=True)
                buf.downloaded[b].record(copy_stream)

            def finish(buf, b, t):
                """Wait until the result in buffer b is downloaded, then deliver frame t."""
                buf.downloaded[b].synchronize()
                deliver(t, buf.out_host[b], dev_id, buf.label)

            def run_single(buf):
                t = next_frame()
                while t is not None:
                    upload(buf, 0, t)
                    buf.uploaded[0].synchronize()
                    project(buf, 0, t)
                    finish(buf, 0, t)
                    t = next_frame()

            def run_double(buf):
                # The two buffers are used in turn.  While buffer b is projected, the
                # next frame is already uploading into the other buffer, and the
                # previous frame is delivered only after the current projection, so
                # its download overlaps with that projection.
                t = next_frame()
                if t is not None:
                    upload(buf, 0, t)
                b = 0
                previous = None                # (buffer, frame) whose result is still downloading
                while t is not None:
                    t_next = next_frame()
                    if t_next is not None:
                        upload(buf, 1 - b, t_next)
                    buf.uploaded[b].synchronize()
                    project(buf, b, t)
                    if previous is not None:
                        finish(buf, *previous)
                    previous = (b, t)
                    t, b = t_next, 1 - b
                if previous is not None:
                    finish(buf, *previous)

            stage = None                       # host buffers of the tiled path, made on first use
            try:
                buf = allocate(2) or allocate(1)
                if buf is not None and buf.depth == 2:
                    run_double(buf)
                elif buf is not None:
                    run_single(buf)
                else:
                    t = next_frame()
                    while t is not None:
                        if stage is None:
                            stage = _TiledHostBuffers(in_shape, out_shape)
                        current = t
                        stage.inp.copy_(frame_of(t))
                        self._project_tiled(t, stage.inp, stage.out, adjoint, dev_id)
                        deliver(t, stage.out, dev_id, 'tiled')
                        t = next_frame()
            except Exception as e:
                errors.append(f"multi-GPU thread (frame {current}): {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
            finally:
                if stage is not None:
                    stage.release()

        # One thread per physical GPU.  A GPU listed twice gets one thread only,
        # since ASTRA does not support two threads driving the same GPU.
        unique_devices = list(dict.fromkeys(self._devices))
        threads = [threading.Thread(target=worker, args=(d,), daemon=True) for d in unique_devices]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()                      # wait until every frame is delivered

        if errors:
            raise RuntimeError(errors[0])
        if not collect:
            return None
        if out is None:
            return result

        # Copy the collected movie into the caller's buffer.
        if isinstance(out, torch.Tensor):
            if self.additive:
                out.add_(result.to(out.device))
            else:
                out.copy_(result.to(out.device))
        else:
            if self.additive:
                out += result.numpy()
            else:
                np.copyto(out, result.numpy())
        return out

    def __repr__(self):
        return (
            f"DynamicOperator("
            f"num_bins={self.num_bins}, "
            f"domain_shape={self.domain_shape}, "
            f"range_shape={self.range_shape})"
        )

    def transpose(self):
        return self._transpose

    def __call__(self, volume, out=None, callback=None):
        return self._fp(volume, out, callback)

    def _device_id(self, t):
        if self._frame_device is not None:
            return self._frame_device[t]
        return self._devices[t % len(self._devices)]

    def device_for(self, t):
        """Return the CUDA device string assigned to frame t."""
        return f'cuda:{self._device_id(t)}'

    def assign_frames(self, frame_lists):
        """Record which device owns which frames, in place.

        frame_lists[d] lists the frames of devices[d], and together the
        lists must cover every frame exactly once.  The operator is the single
        store of this map, so device_for and projector creation agree with
        whatever dealt the frames.  It is set by the caller rather than chosen
        here because the right dealing depends on how the solver's maps couple
        frames, which the operator cannot know.  In place, like rebin, since a
        solver already owns and mutates the operator it was given.  Cached
        projectors are dropped so each is rebuilt on its owner's device.
        """
        if len(frame_lists) != len(self._devices):
            raise ValueError(f"{len(frame_lists)} frame lists for "
                             f"{len(self._devices)} devices")
        owner = [None] * self.num_bins
        for d, frames in zip(self._devices, frame_lists):
            for t in frames:
                if owner[t] is not None:
                    raise ValueError(f"frame {t} assigned twice")
                owner[t] = d
        missing = [t for t, d in enumerate(owner) if d is None]
        if missing:
            raise ValueError(f"frames {missing} assigned to no device")
        self._frame_device = owner
        self.astra_compat_operators = {}

    def frame_lists(self):
        """The frames each device owns, in device order."""
        lists = [[] for _ in self._devices]
        pos = {d: i for i, d in enumerate(self._devices)}
        for t in range(self.num_bins):
            lists[pos[self._device_id(t)]].append(t)
        return lists

    def __getitem__(self, index: Union[int, slice, torch.Tensor]):
        if isinstance(index, torch.Tensor):
            if index.numel() == 1:
                index = int(index.item())
            else:
                raise TypeError("Index must be an int, slice, or scalar torch.Tensor")

        if isinstance(index, int):
            return TomosipoOperator(self._get_operator(index))
        elif isinstance(index, slice):
            start, stop, step = index.indices(self.num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            return self._create_sub_operator(start, stop)
        else:
            raise TypeError("Index must be an integer or a slice")

    def _create_sub_operator(self, start, stop):
        """Create a sub-operator for bins [start:stop]."""
        sub_op = DynamicOperator.__new__(DynamicOperator)
        sub_op.astra_compat_operators = {
            i: self.astra_compat_operators[start + i]
            for i in range(stop - start)
            if (start + i) in self.astra_compat_operators
        }
        sub_op.time_stacked_volume_geometry = self.time_stacked_volume_geometry[start:stop]
        sub_op.scan_geometry = self.scan_geometry[start:stop]
        sub_op.voxel_supersampling = self.voxel_supersampling
        sub_op.detector_supersampling = self.detector_supersampling
        sub_op.additive = self.additive
        sub_op._devices = self._devices
        sub_op._device  = self._device
        sub_op._frame_device = (None if self._frame_device is None
                                else self._frame_device[start:stop])
        sub_op._transpose = DynamicBackprojectionOperator(sub_op)
        return sub_op

    def _coerce_range_shape(self, data):
        T, R, P, C = self.range_shape
        if tuple(data.shape) == (T, R, P, C):
            return data
        if data.ndim == 1:
            return data.reshape(T, R, P, C)
        if data.ndim == 3:  # raw view stream (R, N, C) → (T, R, P, C), grouped by the current bins
            idx = self.scan_geometry.projection_indices.ravel()
            if isinstance(data, torch.Tensor):
                idx = torch.as_tensor(idx, device=data.device)
            data = data[:, idx].reshape(R, T, P, C)
            return data.permute(1, 0, 2, 3).contiguous() if isinstance(data, torch.Tensor) \
                   else np.transpose(data, (1, 0, 2, 3))
        raise ValueError(f"Cannot coerce projection shape {tuple(data.shape)} to {(T, R, P, C)}")

    def _coerce_domain_shape(self, vol):
        T, *S = self.domain_shape
        target = (T, *S)
        if tuple(vol.shape) == target:
            return vol
        if vol.ndim == 1:
            return vol.reshape(target)
        if tuple(vol.shape) == (*S, T):  # last dim is T → move to front
            perm = (vol.ndim - 1,) + tuple(range(vol.ndim - 1))
            return vol.permute(*perm).contiguous() if isinstance(vol, torch.Tensor) \
                   else np.transpose(vol, perm)
        if vol.ndim == len(target) - 1 and S[0] == 1 and tuple(S[1:]) == tuple(vol.shape[1:]):
            return vol.unsqueeze(1) if isinstance(vol, torch.Tensor) else np.expand_dims(vol, 1)
        raise ValueError(f"Cannot coerce volume shape {tuple(vol.shape)} to {target}")

    @property
    def T(self):
        return self.transpose()

    @property
    def domain(self):
        return self.time_stacked_volume_geometry

    @property
    def range(self):
        return self.scan_geometry

    @property
    def domain_shape(self):
        return tsd.links.geometry_shape(self.time_stacked_volume_geometry)

    @property
    def range_shape(self):
        return tsd.links.geometry_shape(self.scan_geometry)

    @property
    def num_bins(self):
        return self.time_stacked_volume_geometry.num_bins

    @property
    def devices(self):
        """GPU device ids this operator distributes frames across."""
        return list(self._devices)


class DynamicBackprojectionOperator:
    """Adjoint operator (backprojection) for dynamic tomography."""

    def __init__(self, parent):
        super(DynamicBackprojectionOperator, self).__init__()
        self.parent = parent

    def __call__(self, projection, out=None, callback=None):
        return self.parent._bp(projection, out, callback)

    def transpose(self):
        return self.parent

    def __getitem__(self, index: Union[int, slice]):
        ts_op = self.parent[index]
        return ts_op.T

    @property
    def T(self):
        return self.transpose()

    @property
    def domain(self):
        return self.parent.range

    @property
    def range(self):
        return self.parent.domain

    @property
    def domain_shape(self):
        return self.parent.range_shape

    @property
    def range_shape(self):
        return self.parent.domain_shape

    @property
    def num_bins(self):
        return self.parent.num_bins


class _Adjoint:
    """Adjoint wrapper returned by TomosipoOperator.T."""
    def __init__(self, op):
        self._op = op

    def __call__(self, y, out=None):
        if isinstance(y, torch.Tensor) and not y.is_contiguous():
            y = y.contiguous()
        return self._op.T(y, out)


class TomosipoOperator:
    """Lightweight wrapper for A[i] that handles contiguity."""
    def __init__(self, op):
        self._op = op

    def __call__(self, x, out=None):
        if isinstance(x, torch.Tensor) and not x.is_contiguous():
            x = x.contiguous()
        return self._op(x, out)

    @property
    def T(self):
        return _Adjoint(self._op)

    @property
    def range_shape(self):
        return self._op.range_shape

    @property
    def domain_shape(self):
        return self._op.domain_shape
