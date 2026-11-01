import torch
import astra
import tomosipo
import tomosipo.torch_support  # enables torch tensors through tomosipo ops
import numpy as np
from types import SimpleNamespace
import tomosipo_dynamic as tsd
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data
from tomosipo_dynamic.DynamicData import DynamicData, is_dynamic_data
from typing import Union
import queue
import threading

# TEMPORARY build marker for the 2026-10-20 server run, remove afterwards.
print(f"[tomosipo_dynamic] DynamicOperator build 2026-10-21 (pinned tiled staging, rebin follows acquisition) "
      f"from {__file__}, tomosipo {tomosipo.__version__}, astra {astra.__version__}", flush=True)

# ASTRA's object registry (link/create/delete) is not thread-safe.
_ASTRA_REG_LOCK = threading.Lock()
# What ASTRA allocates beyond its texture copy of the input, about 25 MiB
# measured on 2.5.0.
_ASTRA_MARGIN = 64 << 20


def _room_for_astra(dev, in_numel):
    """True if device dev can hold ASTRA's texture copy of an input of in_numel
    floats.  ASTRA 2.5 handles a failed GPU allocation inside a GPU-resident
    projection by printing an error and returning normally with a wrong
    output, so the room has to be there before the call."""
    need = in_numel * 4 + _ASTRA_MARGIN
    if torch.cuda.mem_get_info(dev)[0] >= need:
        return True
    torch.cuda.empty_cache()             # cached blocks are invisible to ASTRA's cudaMalloc
    return torch.cuda.mem_get_info(dev)[0] >= need


class _HostStage:
    """Reused host buffers a tiled frame passes through.  They are pinned with
    cudaHostRegister when possible, which makes ASTRA's transfers several times
    faster than through fresh pageable memory, and release() unpins them at
    once.  The portable flag makes the pinning count for every GPU."""

    def __init__(self, in_shape, out_shape):
        cudart = torch.cuda.cudart()
        self.inp = torch.empty(in_shape, dtype=torch.float32)
        self.out = torch.empty(out_shape, dtype=torch.float32)
        self._pinned = [b for b in (self.inp, self.out)
                        if cudart.cudaHostRegister(b.data_ptr(), b.numel() * 4, 1)
                        == cudart.cudaError.success]

    def release(self):
        cudart = torch.cuda.cudart()
        for b in self._pinned:
            cudart.cudaHostUnregister(b.data_ptr())
        self._pinned = []

    def __del__(self):
        self.release()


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
    """
    Create dynamic tomographic operator as a block of tomographic operators.

    The output kind of ``A(X)`` / ``A.T(Y)`` follows the input kind and the
    explicit ``out``/``callback`` arguments; the device count only changes the
    schedule, never the return type: a torch tensor or numpy array comes back
    as the same kind on the input's device, a DynamicData input yields a
    DynamicData output, ``callback=fn`` pushes host frames via ``fn(t, frame)``
    and returns None, and a provided ``out`` buffer is filled and returned.

    devices: int, list of ints, or None.
        Which CUDA device(s) to use.  None or a single int → single-GPU (frames
        that fit run zero-copy; a frame whose projection, including ASTRA's
        texture copy of the input, does not fit the GPU streams out of core via
        ASTRA tiling, except that a stacked movie already on the GPU raises
        MemoryError instead).  A list of ints → standalone inter-frame
        multi-GPU: whole frames are distributed across the GPUs, one worker
        thread per device (see ``stream``).  The list is also read as metadata by
        the frame-parallel engine in ``tsd_algorithms``.
    additive: bool.
        If True, results are accumulated into a caller-provided ``out`` buffer
        instead of overwriting it.  Wherever no such buffer exists (fresh
        allocation, streaming output, multi-GPU collection) the result equals
        the non-additive result.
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

    With several devices, ``stream`` distributes whole frames across them,
    one worker thread per device.  With one device it runs sequentially, so it
    is also safe inside a worker of ``tsd_algorithms``.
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

        # Which device owns each frame.  None means round robin over the
        # devices, the right pattern when the operator is used on its own:
        # projecting a sequence treats every frame independently.  A solver
        # whose maps couple neighbouring frames replaces it through
        # assign_frames, so that every reader of device_for sees one map.
        self._frame_device = None

        self._transpose = DynamicBackprojectionOperator(self)

    def get_init_args(self):
        """Return picklable kwargs for reconstructing this operator in a worker process.

        Workers call ``dynamicoperator(**A.get_init_args(), devices=[device_id])``
        to create an equivalent single-GPU operator in their own CUDA context.
        All returned values are pure Python or numpy, safe to pickle with spawn.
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

        Forwards to ``ScanGeometry.rebin`` (same signature), matches the volume
        geometry's bin count to the new binning, and drops the cached per-frame
        ASTRA projectors, which were built for the old angle grouping.

        Measurements kept as the raw view stream, a 3D array or a DynamicData
        built from one over this scan geometry, follow the new bins with no
        further call.  Data already grouped as (T, R, P, C) hold only the
        binning they were made with.
        """
        self.scan_geometry.rebin(bin_size, num_bins=num_bins, interleaved=interleaved,
                                 drop_last=drop_last)
        self.time_stacked_volume_geometry.rebin(self.scan_geometry.num_bins)
        self.astra_compat_operators = {}
        self._frame_device = None      # sized for the old frame count

    def _create_single_operator(self, i):
        """Create the ASTRA projector for frame index i."""
        return tomosipo.operator(
            self.time_stacked_volume_geometry[i],
            self.scan_geometry[i],
            self.voxel_supersampling,
            self.detector_supersampling,
            self.additive,
        )

    def _get_operator(self, i):
        """Return the projector for frame i, creating it lazily if needed.

        Lazy creation is not thread-safe (dict insertion races), so the multi-GPU
        ``stream`` pre-creates every frame's projector up front; worker threads
        then only read this dict.
        """
        if i not in self.astra_compat_operators:
            dev_id = self._device_id(i)
            with torch.cuda.device(dev_id):
                self.astra_compat_operators[i] = self._create_single_operator(i)
        return self.astra_compat_operators[i]

    def _fp(self, volume, out=None, callback=None):
        return self._apply(volume, adjoint=False, out=out, callback=callback)

    def _bp(self, projection, out=None, callback=None):
        return self._apply(projection, adjoint=True, out=out, callback=callback)

    def _apply(self, data, adjoint, out=None, callback=None):
        """Kind-stable dispatch: the output kind follows the input kind and the
        explicit out/callback arguments; the device count only changes scheduling.

          callback given  -> None (host frames pushed to callback(t, frame))
          out given       -> out, filled
          DynamicData in  -> DynamicData out
          tensor/array in -> same kind out, on the input's device
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")
        out_geom = self.time_stacked_volume_geometry if adjoint else self.scan_geometry

        if len(self._devices) > 1:
            res = self.stream(data, adjoint=adjoint, out=out, callback=callback)
            if callback is not None or out is not None:
                return res            # None, or the filled out buffer
            # deliver in the input's kind (stream collects a host tensor)
            if is_dynamic_data(data):
                return tsd.dynamic_data(out_geom, frame_fn=lambda t: res[t])
            if isinstance(data, np.ndarray):
                return res.numpy()
            if isinstance(data, torch.Tensor) and data.is_cuda:
                return res.to(data.device)
            return res

        # --- single-GPU ---
        if callback is not None:
            frame_fn = self._single_gpu_frames(data, adjoint)
            for t in range(self.num_bins):
                callback(t, frame_fn(t).detach().to('cpu', copy=True))   # the callback owns its frame
            return None

        if is_dynamic_data(data):
            frame_fn = self._single_gpu_frames(data, adjoint)
            if out is not None:
                for t in range(self.num_bins):
                    fr = frame_fn(t)
                    if isinstance(out, torch.Tensor):
                        out[t].copy_(fr)
                    else:
                        out[t] = fr.detach().cpu().numpy()
                return out
            return tsd.dynamic_data(out_geom, frame_fn=frame_fn)

        return self._apply_materialized(data, out, adjoint)

    def _single_gpu_frames(self, data, adjoint):
        """Return a frame_fn producing per-frame results on this operator's
        device, for a materialized or DynamicData input.  The result buffer is
        reused between frames, so callers must copy before the next call if
        they need to retain a frame.  If the first frame's buffers and ASTRA's
        texture copy of it do not fit on the device, every frame is instead
        projected out of core and returned in a reused host buffer."""
        dev = self._device
        op0 = self._get_operator(0)
        in_shape  = tuple(op0.range_shape  if adjoint else op0.domain_shape)
        out_shape = tuple(op0.domain_shape if adjoint else op0.range_shape)

        dyn = is_dynamic_data(data)
        if not dyn:
            data = self._coerce_range_shape(data) if adjoint else self._coerce_domain_shape(data)

        staged = out_buf = stage = None
        resident = None                   # decided at the first frame
        # Which path projected each frame, {t: (device, 'resident' | 'tiled')}.
        self.last_paths = paths = {}

        def frame_fn(i):
            nonlocal staged, out_buf, stage, resident
            f = data.frame_at(i) if dyn else data[i]
            on_gpu = isinstance(f, torch.Tensor) and f.is_cuda
            if resident is None:
                try:
                    out_buf = torch.empty(out_shape, device=dev, dtype=torch.float32)
                    if not on_gpu:
                        staged = torch.empty(in_shape, device=dev, dtype=torch.float32)
                    resident = _room_for_astra(dev, int(np.prod(in_shape)))
                except torch.cuda.OutOfMemoryError:
                    resident = False
                if not resident:
                    staged = out_buf = None
                    torch.cuda.empty_cache()
            if not resident:
                if stage is None:
                    stage = _HostStage(in_shape, out_shape)
                stage.inp.copy_(f if isinstance(f, torch.Tensor)
                                else torch.as_tensor(np.array(f), dtype=torch.float32))
                self._project_tiled(i, stage.inp, stage.out, adjoint, self._devices[0])
                paths[i] = (self._devices[0], 'tiled')
                return stage.out
            if not on_gpu:
                if staged is None:
                    staged = torch.empty(in_shape, device=dev, dtype=torch.float32)
                staged.copy_(f if isinstance(f, torch.Tensor)
                             else torch.as_tensor(np.array(f), dtype=torch.float32))
                f = staged
            elif not f.is_contiguous():
                f = f.contiguous()
            if self.additive:
                out_buf.zero_()   # per-frame ops add; don't accumulate across frames
            op = self._get_operator(i)
            if adjoint:
                op._bp(f, out_buf)
            else:
                op._fp(f, out_buf)
            paths[i] = (self._devices[0], 'resident')
            return out_buf

        return frame_fn

    def _apply_materialized(self, data, out, adjoint):
        """Project a stacked movie frame by frame through tomosipo links, on the
        host or on the device that holds it."""
        if adjoint:
            data, src_geom, dst_geom = self._coerce_range_shape(data), self.scan_geometry, self.time_stacked_volume_geometry
        else:
            data, src_geom, dst_geom = self._coerce_domain_shape(data), self.time_stacked_volume_geometry, self.scan_geometry
        src = _to_link(src_geom, data)
        if out is not None:
            dst = _to_link(dst_geom, out)
        else:
            dst = src.new_empty(self.domain_shape if adjoint else self.range_shape, self.num_bins)
            if self.additive:
                dst.data[:] = 0   # new_empty is uninitialized, add into zeros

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
        """A movie already on a GPU is projected there.  Raise when ASTRA's
        texture copy of one frame does not fit next to it, since ASTRA would
        return a wrong result without an error.  Tiling is not attempted, the
        movie leaves ASTRA's tiler too little of the device to rely on.  Host
        data needs no check, ASTRA tiles it itself."""
        if (isinstance(data, torch.Tensor) and data.is_cuda
                and not _room_for_astra(data.device, frame_numel)):
            raise MemoryError(
                f"no room on {data.device} for the projector's {frame_numel * 4 / 2**20:.0f} MiB "
                f"working copy of a frame next to the movie; pass the movie on the host or as "
                f"a DynamicData to have frames that do not fit tiled out of core")

    def _project_tiled(self, t, src, dst, adjoint, dev_id):
        """Project frame t out of core on GPU dev_id, ASTRA tiling host-resident
        data in z-slabs.  src and dst, contiguous float32 host tensors, are
        linked into ASTRA rather than copied, so dst receives the result in
        place.  The GPU is chosen per algorithm through its GPUindex option, so
        frames on different GPUs tile in parallel, and only ASTRA's object
        registry is serialised."""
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
            # The frame's projector carries the supersampling, which FP3D_CUDA
            # and BP3D_CUDA ignore when given as algorithm options (2.5.0), so
            # tiled frames match the in-core path.
            cfg['ProjectorId'] = op.astra_projector
            cfg['option'] = {'GPUindex': dev_id}
            alg = astra.algorithm.create(cfg)
        astra.algorithm.run(alg)                      # the tiling, outside the lock
        with _ASTRA_REG_LOCK:
            astra.algorithm.delete(alg)
            astra.data3d.delete([vid, sid])           # unlinks, the tensors stay

    def stream(self, data, adjoint=False, callback=None, out=None):
        """Project a whole movie across the operator's GPUs, one worker thread
        per device pulling frames from a shared queue.

        Threads suffice since ASTRA releases the GIL while it projects and the
        data, not a process-global setting, chooses each frame's GPU.  ``data``
        is a materialized tensor or a streaming DynamicData.  With ``callback``,
        ``callback(t, frame)`` receives each output frame as its own host
        tensor and nothing is returned, so an oversized output movie is never
        held.  Otherwise the result is collected into one host tensor.
        ``self.last_paths`` records, per frame, the device and the path that
        projected it, {t: (device, 'double' | 'single' | 'tiled')}.  ASTRA's own
        multi-GPU mode, which splits one frame across devices, is not used.
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")

        T = self.num_bins
        # Every projector is built here, the workers only read them, since
        # building them from several threads would race.
        for t in range(T):
            self._get_operator(t)
        per = self._get_operator(0)
        out_shape = tuple(per.domain_shape if adjoint else per.range_shape)
        in_shape  = tuple(per.range_shape  if adjoint else per.domain_shape)
        in_numel = int(np.prod(in_shape))

        dyn = is_dynamic_data(data)
        if not dyn:
            data = self._coerce_range_shape(data) if adjoint else self._coerce_domain_shape(data)

        def frame_of(t):
            fr = data.frame_at(t) if dyn else data[t]
            if not isinstance(fr, torch.Tensor):
                fr = torch.as_tensor(np.asarray(fr, dtype=np.float32))
            return fr

        collect = callback is None
        result = torch.empty((T,) + out_shape, dtype=torch.float32) if collect else None
        callback_lock = threading.Lock()
        self.last_paths = paths = {}
        q = queue.Queue()
        for t in range(T):
            q.put(t)
        errors = []

        def worker(dev_id):
            # Each device picks its regime once, from what fits next to ASTRA's
            # texture copy of the input (see _room_for_astra):
            #   double  two buffers, the next frame's upload and the previous
            #           frame's download overlap the current projection
            #   single  one buffer, resident on the GPU but serial
            #   tiled   the frame does not fit, ASTRA tiles it from host memory
            dev = torch.device(f'cuda:{dev_id}')
            cp = torch.cuda.Stream(device=dev)            # copies run beside the projection
            now = None                                    # frame in progress, for errors

            def pull():
                try:
                    return q.get_nowait()
                except queue.Empty:
                    return None

            def alloc(depth):
                try:
                    in_g  = [torch.empty(in_shape,  device=dev, dtype=torch.float32) for _ in range(depth)]
                    out_g = [torch.empty(out_shape, device=dev, dtype=torch.float32) for _ in range(depth)]
                    fits = _room_for_astra(dev, in_numel)
                except torch.cuda.OutOfMemoryError:
                    fits = False
                if not fits:
                    in_g = out_g = None                   # release what did fit
                    torch.cuda.empty_cache()
                    return None
                try:
                    in_h  = [torch.empty(in_shape,  dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                    out_h = [torch.empty(out_shape, dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                except Exception:                         # pinning may fail, then pageable
                    in_h  = [torch.empty(in_shape,  dtype=torch.float32) for _ in range(depth)]
                    out_h = [torch.empty(out_shape, dtype=torch.float32) for _ in range(depth)]
                return SimpleNamespace(
                    label='double' if depth == 2 else 'single',
                    in_g=in_g, out_g=out_g, in_h=in_h, out_h=out_h,
                    e_in=[torch.cuda.Event() for _ in range(depth)],
                    e_out=[torch.cuda.Event() for _ in range(depth)])

            def prefetch(B, b, t):                        # host to pinned, then async upload
                B.in_h[b].copy_(frame_of(t))
                with torch.cuda.stream(cp):
                    B.in_g[b].copy_(B.in_h[b], non_blocking=True)
                B.e_in[b].record(cp)

            def compute(B, b, t):                         # returns once the projection is done
                nonlocal now
                now = t
                op = self._get_operator(t)
                if self.additive:
                    B.out_g[b].zero_()                    # frames must not accumulate
                (op._bp if adjoint else op._fp)(B.in_g[b], B.out_g[b])
                with torch.cuda.stream(cp):               # async download, overlaps the next projection
                    B.out_h[b].copy_(B.out_g[b], non_blocking=True)
                B.e_out[b].record(cp)

            def drain(B, b, t):                           # deliver one finished frame
                B.e_out[b].synchronize()
                if collect:
                    result[t].copy_(B.out_h[b])           # disjoint rows, no lock needed
                else:
                    fr = B.out_h[b].clone()               # the callback owns its frame
                    with callback_lock:
                        callback(t, fr)
                paths[t] = (dev_id, B.label)

            def run_single(B):
                t = pull()
                while t is not None:
                    prefetch(B, 0, t)
                    B.e_in[0].synchronize()
                    compute(B, 0, t)
                    drain(B, 0, t)
                    t = pull()

            def run_double(B):
                cur = pull()
                if cur is not None:
                    prefetch(B, 0, cur)
                b, prev = 0, None                         # prev = (buffer, frame) still downloading
                while cur is not None:
                    nxt = pull()
                    if nxt is not None:
                        prefetch(B, 1 - b, nxt)
                    B.e_in[b].synchronize()
                    compute(B, b, cur)
                    if prev is not None:                  # deliver one frame behind
                        drain(B, *prev)
                    prev = (b, cur)
                    cur, b = nxt, 1 - b
                if prev is not None:
                    drain(B, *prev)

            def tiled(t, stage):
                nonlocal now
                now = t
                stage.inp.copy_(frame_of(t))
                self._project_tiled(t, stage.inp, stage.out, adjoint, dev_id)
                if collect:
                    result[t].copy_(stage.out)
                else:
                    fr = stage.out.clone()                # the callback owns its frame
                    with callback_lock:
                        callback(t, fr)
                paths[t] = (dev_id, 'tiled')

            stage = None
            try:
                B = alloc(2) or alloc(1)
                if B is not None:
                    (run_double if B.label == 'double' else run_single)(B)
                    return
                t = pull()
                while t is not None:
                    stage = stage or _HostStage(in_shape, out_shape)
                    tiled(t, stage)
                    t = pull()
            except Exception as e:
                errors.append(f"multi-GPU thread (frame {now}): {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
            finally:
                if stage is not None:
                    stage.release()

        # One thread per physical GPU, so no two threads drive the same device,
        # which ASTRA does not support.
        threads = [threading.Thread(target=worker, args=(d,), daemon=True)
                   for d in dict.fromkeys(self._devices)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        if errors:
            raise RuntimeError(errors[0])
        if result is None:
            return None
        if out is not None:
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
        return result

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

        ``frame_lists[d]`` lists the frames of ``devices[d]``, and together the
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
