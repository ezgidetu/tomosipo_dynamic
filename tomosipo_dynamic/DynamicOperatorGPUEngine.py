import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import astra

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
    for every GPU. If it fails, the buffers still work though now slower.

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

def _project_tiled(op, src, dst, adjoint, dev_id):
    """Project a frame with its projector op on GPU dev_id while the data stays in host memory.

    This is the path for a frame that does not fit on the GPU. ASTRA
    moves the host data to the GPU in z-slabs (tiles), projects each slab
    and writes the result back to host memory.

    src and dst are contiguous float32 host tensors. They are linked into
    ASTRA, so ASTRA writes the result straight into dst.

    Worker threads for different GPUs may call this at the same time.
    Each call chooses its GPU through the GPUindex option, so the
    projections run in parallel.  Only the calls that change ASTRA's
    object registry (link, create, delete) are serialised trhoguh _ASTRA_REG_LOCK."""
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


class _MultiGpuProjection:
    """One projection of a whole movie on several GPUs at the same time.

    Every frame is projected independently of the others, so the frames
    can be handed out to the GPUs one by one. All frame indices go into
    one shared queue. One worker thread per GPU, a _GpuWorker, repeatedly
    takes the next index from the queue, projects that frame on its GPU
    and hands the result to deliver().

    Why threads and not processes: ASTRA releases Python's global interpreter
    lock while it projects, so threads on different GPUs can run at the same time.
    ASTRA projects on the GPU where the data is, so each thread only has to keep its
    buffers on its own GPU, and one process can use all GPUs. Note that, ASTRA's own
    multi-GPU mode, which splits a single frame across GPUs, is not used.

    With callback, callback(t, frame) receives every output frame as its
    own host tensor, so the output movie is never held in memory at once.
    Otherwise the frames are collected into one host tensor, self.result.

    self.paths records the GPU and the path that projected each frame,
    as {t: (device, 'double' or 'single' or 'tiled')}.
    """

    def __init__(self, operator, data, adjoint, callback):
        self.operator = operator
        self.data = data
        self.is_dynamic = is_dynamic_data(data)
        self.adjoint = adjoint
        self.callback = callback
        num_frames = operator.num_bins

        # Build every frame's projector now, in this thread. Building registers
        # a projector in ASTRA's object registry, which is not thread-safe. The
        # workers only use the finished projectors.
        for t in range(num_frames):
            operator._get_operator(t)

        # All frames have the same shapes, so frame 0 describes them all.
        op0 = operator._get_operator(0)
        if adjoint:
            self.in_shape, self.out_shape = tuple(op0.range_shape), tuple(op0.domain_shape)
        else:
            self.in_shape, self.out_shape = tuple(op0.domain_shape), tuple(op0.range_shape)
        self.in_numel = int(np.prod(self.in_shape))

        # Without a callback, the results are collected into one
        # host tensor for the whole output movie.
        if callback is None:
            self.result = torch.empty((num_frames,) + self.out_shape, dtype=torch.float32)
        else:
            self.result = None
        self.callback_lock = threading.Lock()  # the callback is called by one thread at a time

        # The shared work queue holds every frame index once.
        self.frame_queue = queue.Queue()
        for t in range(num_frames):
            self.frame_queue.put(t)

        self.paths = {}

    def run(self):
        """Project every frame. Return the collected movie, or None with a callback."""
        # One thread per physical GPU.  A GPU listed twice gets one thread only,
        # since ASTRA does not support two threads driving the same GPU.
        unique_devices = list(dict.fromkeys(self.operator._devices))
        with ThreadPoolExecutor(max_workers=len(unique_devices)) as pool:
            futures = [pool.submit(_GpuWorker(self, d).run) for d in unique_devices]
        for future in futures:
            future.result()       # raises the first worker error, with its own type
        return self.result

    def frame_of(self, t):
        """Input frame t as a float32 tensor, on the host or a GPU."""
        frame = self.data.frame_at(t) if self.is_dynamic else self.data[t]
        if not isinstance(frame, torch.Tensor):
            frame = torch.as_tensor(np.asarray(frame, dtype=np.float32))
        return frame

    def next_frame(self):
        """Take the next frame index from the shared queue, None when it is empty."""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def deliver(self, t, host_frame, dev_id, path):
        """Hand output frame t in host memory, to its destination."""
        if self.callback is None:
            self.result[t].copy_(host_frame)   # every frame has its own row, no lock needed
        else:
            frame = host_frame.clone()         # the callback gets its own copy
            with self.callback_lock:
                self.callback(t, frame)
        self.paths[t] = (dev_id, path)


class _GpuWorker:
    """Projects frames of a _MultiGpuProjection on GPU dev_id until the
    shared queue is empty.

    The worker picks one of three paths once, at the start, from how much
    fits on its GPU next to ASTRA's working copy of one input frame
        double  two buffers, transfers overlap with the projection
        single  one buffer, upload, project and download one after another
        tiled   not even one frame fits, ASTRA projects from host memory
    """

    def __init__(self, job, dev_id):
        self.job = job
        self.dev_id = dev_id
        self.device = torch.device(f'cuda:{dev_id}')
        # Copies between host and GPU run on their own CUDA stream, so they can
        # run while ASTRA projects.
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.buf = None

    def run(self):
        self.buf = self._allocate(2) or self._allocate(1)
        if self.buf is None:
            self._run_tiled()
        elif self.buf.depth == 2:
            self._run_double()
        else:
            self._run_single()

    def _allocate(self, depth):
        """Set up depth buffers on this GPU, or return None if they do not
        fit next to ASTRA's working copy of one input frame."""
        in_shape, out_shape = self.job.in_shape, self.job.out_shape
        try:
            in_gpu = [torch.empty(in_shape, device=self.device, dtype=torch.float32) for _ in range(depth)]
            out_gpu = [torch.empty(out_shape, device=self.device, dtype=torch.float32) for _ in range(depth)]
            fits = _room_for_astra(self.device, self.job.in_numel)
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

    def _upload(self, b, t):
        """Start copying input frame t into buffer b on the GPU, without waiting."""
        buf = self.buf
        buf.in_host[b].copy_(self.job.frame_of(t))
        with torch.cuda.stream(self.copy_stream):
            buf.in_gpu[b].copy_(buf.in_host[b], non_blocking=True)
        buf.uploaded[b].record(self.copy_stream)

    def _project(self, b, t):
        """Project the frame in buffer b, then start downloading the result."""
        buf = self.buf
        op = self.job.operator._get_operator(t)
        if self.job.operator.additive:
            buf.out_gpu[b].zero_()     # every frame starts from zero
        if self.job.adjoint:
            op._bp(buf.in_gpu[b], buf.out_gpu[b])
        else:
            op._fp(buf.in_gpu[b], buf.out_gpu[b])
        # The projection call returns once it is finished, so the download
        # can start now and run during the next projection.
        with torch.cuda.stream(self.copy_stream):
            buf.out_host[b].copy_(buf.out_gpu[b], non_blocking=True)
        buf.downloaded[b].record(self.copy_stream)

    def _finish(self, b, t):
        """Wait until the result in buffer b is downloaded, then deliver frame t."""
        self.buf.downloaded[b].synchronize()
        self.job.deliver(t, self.buf.out_host[b], self.dev_id, self.buf.label)

    def _run_single(self):
        t = self.job.next_frame()
        while t is not None:
            self._upload(0, t)
            self.buf.uploaded[0].synchronize()
            self._project(0, t)
            self._finish(0, t)
            t = self.job.next_frame()

    def _run_double(self):
        # The two buffers are used in turn.  While buffer b is projected, the
        # next frame is already uploading into the other buffer, and the
        # previous frame is delivered only after the current projection, so
        # its download overlaps with that projection.
        t = self.job.next_frame()
        if t is not None:
            self._upload(0, t)
        b = 0
        previous = None                # (buffer, frame) whose result is still downloading
        while t is not None:
            t_next = self.job.next_frame()
            if t_next is not None:
                self._upload(1 - b, t_next)
            self.buf.uploaded[b].synchronize()
            self._project(b, t)
            if previous is not None:
                self._finish(*previous)
            previous = (b, t)
            t, b = t_next, 1 - b
        if previous is not None:
            self._finish(*previous)

    def _run_tiled(self):
        t = self.job.next_frame()
        if t is None:
            return                     # other GPUs took every frame, pin nothing
        stage = _TiledHostBuffers(self.job.in_shape, self.job.out_shape)
        try:
            while t is not None:
                stage.inp.copy_(self.job.frame_of(t))
                _project_tiled(self.job.operator._get_operator(t), stage.inp, stage.out, self.job.adjoint, self.dev_id)
                self.job.deliver(t, stage.out, self.dev_id, 'tiled')
                t = self.job.next_frame()
        finally:
            stage.release()
