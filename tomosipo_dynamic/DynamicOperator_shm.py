import torch
import tomosipo
import numpy as np
import multiprocessing as mp
import threading
import queue as _queue
import tomosipo_dynamic as tsd
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data
from tomosipo_dynamic.DynamicData import DynamicData, is_dynamic_data
from multiprocessing.shared_memory import SharedMemory #pageble SM: can be swapped to disk by OS
from typing import Union


# ---------------------------------------------------------------------------
# Lazy FP placeholder for multi-GPU auto-fusion
# ---------------------------------------------------------------------------

class _LazyMultiGpuFp:
    """
    Returned by DynamicOperator._fp (multi-GPU) instead of immediately dispatching.

    Defers the FP dispatch until the first frame_at() call so that _bp can
    intercept A.T(A(x_dyn)) and route it through the fused fpbp dispatch
    without paying for a standalone FP pass first.

    If the caller accesses frames directly (e.g. the FP-only benchmark loop),
    the full FP dispatch fires lazily on the first frame_at() call and the
    results are cached for subsequent calls.
    """
    def __init__(self, operator, x_dyn, T):
        self._operator  = operator
        self._x_dyn     = x_dyn
        self._T         = T
        self._proj_tensors = None  # populated on first _materialize() call

    def _materialize(self):
        if self._proj_tensors is not None:
            return
        def _get_frame(t):
            return self._x_dyn.frame_at(t)
        proj_results = self._operator._dispatch_workers('fp', _get_frame, self._T)
        self._proj_tensors = [torch.from_numpy(r) for r in proj_results]

    def frame_at(self, i):
        self._materialize()
        return self._proj_tensors[i]

    def __len__(self):
        return self._T

    def __iter__(self):
        for i in range(self._T):
            yield self.frame_at(i)


# ---------------------------------------------------------------------------
# Worker process (module-level so spawn can pickle it)
# ---------------------------------------------------------------------------

def _mp_worker_shm(rank, dev_id, my_frames, geom_args, task_q, result_q,
                   vol_shm_name, vol_shape, proj_shm_name, proj_shape):
    """
    Persistent worker owning ASTRA operators for *my_frames* on *dev_id*.

    IPC protocol (zero tensor serialisation):
      task_q  receives : ('fp'|'bp', frame_idx)  — two small ints
      result_q sends   : frame_idx               — one small int
      Terminates on  : None in task_q

    Data lives in POSIX shared memory; queues carry only frame indices.

    H2D/D2H use pre-allocated pinned CPU buffers so CUDA direct memory access runs faster than
    those with pageable SHM memory (which requires an internal CUDA staging copy).
    """
    import traceback
    try:
        torch.cuda.set_device(dev_id)
        tsvg, sg, vs, ds, additive = geom_args
        ops = {}
        for i in my_frames:
            with torch.cuda.device(dev_id):
                ops[i] = tomosipo.operator(tsvg[i], sg[i], vs, ds, additive)

        vol_shm  = SharedMemory(name=vol_shm_name)
        proj_shm = SharedMemory(name=proj_shm_name)
        vol_arr  = np.ndarray(vol_shape,  dtype=np.float32, buffer=vol_shm.buf)
        proj_arr = np.ndarray(proj_shape, dtype=np.float32, buffer=proj_shm.buf)

        # Pre-allocate pinned CPU staging buffers.
        # SHM memory is pageable; .to(device) from pageable memory goes through
        # a CUDA bounce buffer at ~5-10 GB/s.  Copying SHM→pinned first (plain
        # memcpy, ~40 GB/s) lets the subsequent H2D DMA run at PCIe line rate.
        pin_vol  = torch.empty(vol_shape,  dtype=torch.float32).pin_memory()
        pin_proj = torch.empty(proj_shape, dtype=torch.float32).pin_memory()
        pin_vol_arr  = pin_vol.numpy()   # numpy view into pinned pages
        pin_proj_arr = pin_proj.numpy()

        # Pre-allocate GPU input/output buffers, one pair per worker.
        # Without this, every frame incurs cudaMalloc(504 MB) + cudaFree for the
        # input and cudaMalloc(proj_size) + cudaFree for the FP output.
        # PyTorch's caching allocator usually avoids actual cudaMalloc after warmup
        # but still pays allocator bookkeeping overhead.  More importantly, without
        # a pre-allocated output the operator cannot do an in-place write; it must
        # return a freshly-created tensor whose lifetime the caller manages.
        # Reusing x_buf / y_buf each frame mirrors what the single-GPU streaming
        # path does with vol_in / proj_out.
        target = torch.device(f'cuda:{dev_id}')
        x_buf = torch.empty(vol_shape,  dtype=torch.float32, device=target)
        y_buf = torch.empty(proj_shape, dtype=torch.float32, device=target)

        result_q.put(('ready', rank))
    except Exception as e:
        traceback.print_exc()
        result_q.put(('error', rank, str(e)))
        return

    while True:
        task = task_q.get()
        if task is None:
            vol_shm.close()
            proj_shm.close()
            break
        mode, frame_idx = task
        try:
            torch.cuda.reset_peak_memory_stats(dev_id)
            if mode == 'fp':
                # SHM → pinned CPU (plain memcpy, ~13 ms for 504 MB)
                np.copyto(pin_vol_arr, vol_arr)
                # pinned CPU → pre-alloc GPU (in-place DMA, ~16 ms; no cudaMalloc)
                x_buf.copy_(pin_vol)
                # ASTRA FP into pre-alloc output (no cudaMalloc for output tensor)
                ops[frame_idx]._fp(x_buf, y_buf)
                # pre-alloc GPU → pinned CPU (DMA, ~1 ms for 27 MB proj)
                pin_proj.copy_(y_buf)
                # pinned CPU → SHM (~1 ms)
                np.copyto(proj_arr, pin_proj_arr)
            elif mode == 'fpbp':
                # Fused FP then BP: vol_shm → GPU → FP → BP → vol_shm.
                # proj never leaves the worker — eliminates 10 GB parent accumulation.
                np.copyto(pin_vol_arr, vol_arr)        # SHM → pinned
                x_buf.copy_(pin_vol)                   # pinned → GPU
                ops[frame_idx]._fp(x_buf, y_buf)       # FP: vol → proj (y_buf internal)
                ops[frame_idx]._bp(y_buf, x_buf)       # BP: proj → vol (reuse x_buf)
                pin_vol.copy_(x_buf)                   # GPU → pinned
                np.copyto(vol_arr, pin_vol_arr)        # pinned → SHM (vol result)
            else:
                np.copyto(pin_proj_arr, proj_arr)
                y_buf.copy_(pin_proj)
                ops[frame_idx]._bp(y_buf, x_buf)
                pin_vol.copy_(x_buf)
                np.copyto(vol_arr, pin_vol_arr)
            peak = torch.cuda.max_memory_allocated(dev_id) / 1e6
            result_q.put(('ok', frame_idx, peak))
        except Exception as e:
            traceback.print_exc()
            result_q.put(('error', frame_idx, str(e)))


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

    devices: int, list of ints, or None.
        Specifies which CUDA device(s) to use.  Currently only the first entry
        is used (single-GPU mode).  Pass e.g. devices=[0] or devices=2.
        None defaults to cuda:0.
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
    """
    def __init__(self, time_stacked_volume_geometry, scan_geometry,
                 voxel_supersampling=1, detector_supersampling=1, additive=False,
                 devices=None):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry
        self.voxel_supersampling = voxel_supersampling
        self.detector_supersampling = detector_supersampling
        self.additive = additive
        self._num_bins = time_stacked_volume_geometry.num_bins
        self.astra_compat_operators = {}

        # Normalise devices: None/int → single-GPU list
        if devices is None:
            self._devices = None          # single-GPU, no workers
        elif isinstance(devices, int):
            self._devices = [devices]
        else:
            self._devices = list(devices)

        # Primary device for the single-GPU streaming path
        first_dev = self._devices[0] if self._devices else 0
        self._device = torch.device(f'cuda:{first_dev}')

        # Worker pool (only for multi-GPU)
        self._workers_active        = False
        self._worker_procs          = []
        self._task_queues           = []   # one per worker (rank order)
        self._result_queue          = None
        self._dev_bufs              = []   # one _DeviceBuffers per worker (rank order)
        self._last_dispatch_peak_mb = 0.0  # updated after each _dispatch_workers call

        if self._devices is not None and len(self._devices) > 1:
            self._start_workers()

        self._transpose = DynamicBackprojectionOperator(self)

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
        """Return the projector for frame i, creating it lazily if needed."""
        if i not in self.astra_compat_operators:
            self.astra_compat_operators[i] = self._create_single_operator(i)
        return self.astra_compat_operators[i]

    # ------------------------------------------------------------------
    # Multi-GPU worker pool
    # ------------------------------------------------------------------

    class _DeviceBuffers:
        """One vol_shm + one proj_shm slot for one worker (one frame at a time)."""
        def __init__(self, vol_shape, proj_shape):
            vol_bytes  = int(np.prod(vol_shape))  * 4
            proj_bytes = int(np.prod(proj_shape)) * 4
            self.vol_shm  = SharedMemory(create=True, size=max(vol_bytes,  1))
            self.proj_shm = SharedMemory(create=True, size=max(proj_bytes, 1))
            self.vol_shape  = tuple(vol_shape)
            self.proj_shape = tuple(proj_shape)

        def vol_array(self):
            return np.ndarray(self.vol_shape,  dtype=np.float32, buffer=self.vol_shm.buf)

        def proj_array(self):
            return np.ndarray(self.proj_shape, dtype=np.float32, buffer=self.proj_shm.buf)

        def close(self):
            for shm in (self.vol_shm, self.proj_shm):
                try: shm.unlink()
                except Exception: pass
                try: shm.close()
                except Exception: pass

    def _start_workers(self):
        """Spawn one persistent worker per GPU; block until all are ready."""
        n = len(self._devices)
        # Per-frame shapes from geometry (index 0 = T, rest = spatial/projection)
        vol_shape_1  = tuple(self.domain_shape)[1:]
        proj_shape_1 = tuple(self.range_shape)[1:]

        geom_args = (
            self.time_stacked_volume_geometry,
            self.scan_geometry,
            self.voxel_supersampling,
            self.detector_supersampling,
            self.additive,
        )

        ctx = mp.get_context('spawn')
        self._result_queue = ctx.Queue()

        for rank, dev_id in enumerate(self._devices):
            # Frames assigned to this worker: rank, rank+n, rank+2n, ...
            my_frames = list(range(rank, self._num_bins, n))
            buf = self._DeviceBuffers(vol_shape_1, proj_shape_1)
            task_q = ctx.Queue()
            p = ctx.Process(
                target=_mp_worker_shm,
                args=(rank, dev_id, my_frames, geom_args,
                      task_q, self._result_queue,
                      buf.vol_shm.name, vol_shape_1,
                      buf.proj_shm.name, proj_shape_1),
                daemon=True,
            )
            p.start()
            self._worker_procs.append(p)
            self._task_queues.append(task_q)
            self._dev_bufs.append(buf)

        # Wait for all workers to finish building their ASTRA operators
        ready = set()
        while len(ready) < n:
            msg = self._result_queue.get(timeout=120)
            if msg[0] == 'error':
                raise RuntimeError(f"Worker rank {msg[1]} failed during init: {msg[2]}")
            assert msg[0] == 'ready'
            ready.add(msg[1])
            print(f"[DynamicOperator] worker rank {msg[1]} (GPU {self._devices[msg[1]]}) ready"
                  f"  ({len(ready)}/{n})", flush=True)

        self._workers_active = True
        print(f"[DynamicOperator] {n} workers ready on GPUs {self._devices}", flush=True)

    def _stop_workers(self):
        """Send stop signal, join all workers, release SHM."""
        if not self._workers_active:
            return
        for q in self._task_queues:
            q.put(None)
        for p in self._worker_procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate(); p.join()
        for buf in self._dev_bufs:
            buf.close()
        self._workers_active = False
        self._worker_procs  = []
        self._task_queues   = []
        self._dev_bufs      = []
        self._result_queue  = None

    def __del__(self):
        try:
            self._stop_workers()
        except Exception:
            pass

    def _dispatch_workers(self, mode, get_input_frame, T):
        import time as _time
        n = len(self._devices)
        results = [None] * T

        _t_shm  = 0.0
        _t_wait = 0.0
        _t_copy = 0.0
        _t_load = 0.0

        _pf_data   = [None] * T
        _pf_events = [threading.Event() for _ in range(T)]

        def _prefetch_all():
            for t in range(T):
                _pf_data[t] = get_input_frame(t)   # may be np or torch
                _pf_events[t].set()

        _pf_thread = threading.Thread(target=_prefetch_all, daemon=True)
        _pf_thread.start()

        # NEW helper: convert any input to an np.ndarray view or copy
        def _to_numpy_view(x):
            # Torch tensor input
            if isinstance(x, torch.Tensor):
                # If already on CPU and contiguous float32, try zero‑copy where possible
                if not x.is_cuda:
                    if not x.is_contiguous():
                        x = x.contiguous()
                    if x.dtype != torch.float32:
                        x = x.to(torch.float32)
                    return x.numpy()
                # CUDA tensor: copy to pinned CPU, then view
                cpu_pinned = torch.empty_like(x, device='cpu', pin_memory=True)
                cpu_pinned.copy_(x)        # D2H DMA
                return cpu_pinned.numpy()  # view into pinned pages
            # NumPy input
            arr = np.asarray(x, dtype=np.float32)
            return arr

        def _send(rank, frame_idx):
            nonlocal _t_load, _t_shm
            t0 = _time.perf_counter()
            _pf_events[frame_idx].wait()
            _t_load += _time.perf_counter() - t0

            x = _pf_data[frame_idx]
            _pf_data[frame_idx] = None

            # Normalize to numpy view
            arr_np = _to_numpy_view(x)

            t0 = _time.perf_counter()
            if mode in ('fp', 'fpbp'):
                self._dev_bufs[rank].vol_array()[:] = arr_np
            else:
                self._dev_bufs[rank].proj_array()[:] = arr_np
            _t_shm += _time.perf_counter() - t0

            self._task_queues[rank].put((mode, frame_idx))

        # Prime: one task per worker
        for rank in range(min(n, T)):
            _send(rank, rank)
        next_for = {rank: rank + n for rank in range(n)}

        worker_peak = {}   # rank -> max peak MB seen this dispatch

        _t0_total = _time.perf_counter()
        received = 0
        while received < T:
            t0 = _time.perf_counter()
            msg = self._result_queue.get(timeout=300)
            _t_wait += _time.perf_counter() - t0

            tag = msg[0]
            if tag == 'error':
                raise RuntimeError(f"Worker error on frame {msg[1]}: {msg[2]}")
            # ('ok', frame_idx, peak_mb)
            _, frame_idx, peak_mb = msg
            rank = frame_idx % n
            worker_peak[rank] = max(worker_peak.get(rank, 0.0), peak_mb)

            # Copy result out before SHM is overwritten by next _send
            t0 = _time.perf_counter()
            if mode == 'fp':
                results[frame_idx] = self._dev_bufs[rank].proj_array().copy()
            else:
                results[frame_idx] = self._dev_bufs[rank].vol_array().copy()
            _t_copy += _time.perf_counter() - t0

            received += 1
            next_t = next_for[rank]
            if next_t < T:
                _send(rank, next_t)
            next_for[rank] = next_t + n

        _pf_thread.join()
        _t_total = _time.perf_counter() - _t0_total
        print(f"  [dispatch {mode} T={T} n={n}]  "
              f"pf_wait={_t_load*1e3:.0f}ms  shm_write={_t_shm*1e3:.0f}ms  "
              f"wait={_t_wait*1e3:.0f}ms  "
              f"shm_copy={_t_copy*1e3:.0f}ms  total={_t_total*1e3:.0f}ms", flush=True)

        # Store for benchmark queries: sum of per-GPU peaks this dispatch
        self._last_dispatch_peak_mb = sum(worker_peak.values())
        return results

    def _fp(self, volume, out=None):
        # --- streaming path: lazy DynamicData output ---
        if is_dynamic_data(volume):
            # --- multi-GPU: return lazy placeholder (dispatch deferred) ---
            # _bp will intercept this to auto-fuse A.T(A(x)) into one fpbp dispatch.
            # If the caller accesses frames directly the dispatch fires on first frame_at().
            if self._workers_active:
                return _LazyMultiGpuFp(self, volume, self._num_bins)

            # --- single-GPU: shared buffer lazy frame_fn (unchanged) ---
            dev = self._device
            per_frame_domain_shape = self._get_operator(0).domain_shape
            per_frame_range_shape  = self._get_operator(0).range_shape

            vol_in   = None
            proj_out = torch.empty(per_frame_range_shape, device=dev, dtype=torch.float32)

            def fp_frame_fn(i):
                nonlocal vol_in
                x_i = volume.frame_at(i)
                if not (isinstance(x_i, torch.Tensor) and x_i.is_cuda):
                    if vol_in is None:
                        vol_in = torch.empty(per_frame_domain_shape, device=dev, dtype=torch.float32)
                    vol_in.copy_(x_i if isinstance(x_i, torch.Tensor)
                                 else torch.as_tensor(np.array(x_i), dtype=torch.float32))
                    x_i = vol_in
                self._get_operator(i)._fp(x_i, proj_out)
                return proj_out

            return tsd.dynamic_data(self.scan_geometry, frame_fn=fp_frame_fn)

        # --- materialized path ---
        volume = self._coerce_domain_shape(volume)
        tsvlink = _to_link(self.time_stacked_volume_geometry, volume)

        if out is not None:
            slink = _to_link(self.scan_geometry, out)
        else:
            slink = tsvlink.new_empty(self.range_shape, self.num_bins)

        vlinks = []
        plinks = []
        for i in range(self._num_bins):
            xi_view = tsvlink.data[i, ...]
            yi_view = slink.data[i, ...]
            if isinstance(xi_view, torch.Tensor) and not xi_view.is_contiguous():
                xi_view = xi_view.contiguous()
            vlinks.append(tomosipo.link(self.time_stacked_volume_geometry[i], xi_view))
            plinks.append(tomosipo.link(self.scan_geometry[i], yi_view))

        for i in range(self._num_bins):
            direct_fp(self._get_operator(i).astra_projector, vlinks[i], plinks[i], additive=False)

        return slink.data

    def _bp(self, projection, out=None):
        # --- auto-fuse: A.T(A(x_dyn)) → single fpbp dispatch (no standalone FP pass) ---
        if isinstance(projection, _LazyMultiGpuFp) and projection._operator is self:
            return self.fpbp(projection._x_dyn)

        # --- streaming path: lazy DynamicData output ---
        if is_dynamic_data(projection):
            # --- multi-GPU: eager parallel dispatch ---
            if self._workers_active:
                T = self._num_bins

                def _get_proj_frame(t):
                    y = projection.frame_at(t)
                    return y

                vol_results = self._dispatch_workers('bp', _get_proj_frame, T)
                vol_tensors = [torch.from_numpy(r) for r in vol_results]
                return tsd.dynamic_data(self.time_stacked_volume_geometry,
                                        frame_fn=lambda i: vol_tensors[i])

            # --- single-GPU: shared buffer lazy frame_fn (unchanged) ---
            dev = self._device
            per_frame_domain_shape = self._get_operator(0).domain_shape
            per_frame_range_shape  = self._get_operator(0).range_shape

            proj_in = None
            vol_out = torch.empty(per_frame_domain_shape, device=dev, dtype=torch.float32)

            def bp_frame_fn(i):
                nonlocal proj_in
                y_i = projection.frame_at(i)
                if not (isinstance(y_i, torch.Tensor) and y_i.is_cuda):
                    if proj_in is None:
                        proj_in = torch.empty(per_frame_range_shape, device=dev, dtype=torch.float32)
                    proj_in.copy_(y_i if isinstance(y_i, torch.Tensor)
                                  else torch.as_tensor(np.array(y_i), dtype=torch.float32))
                    y_i = proj_in
                self._get_operator(i)._bp(y_i, vol_out)
                return vol_out

            return tsd.dynamic_data(self.time_stacked_volume_geometry, frame_fn=bp_frame_fn)

        # --- materialized path ---
        projection = self._coerce_range_shape(projection)
        slink = _to_link(self.scan_geometry, projection)

        if out is not None:
            tsvlink = _to_link(self.time_stacked_volume_geometry, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, self._num_bins)

        vlinks = []
        plinks = []
        for i in range(self._num_bins):
            yi = slink.data[i, ...]
            xi = tsvlink.data[i, ...]
            if isinstance(yi, torch.Tensor) and not yi.is_contiguous():
                yi = yi.contiguous()
            if isinstance(xi, torch.Tensor) and not xi.is_contiguous():
                xi = xi.contiguous()
            plinks.append(tomosipo.link(self.scan_geometry[i], yi))
            vlinks.append(tomosipo.link(self.time_stacked_volume_geometry[i], xi))

        for i in range(self._num_bins):
            direct_bp(self._get_operator(i).astra_projector, vlinks[i], plinks[i], additive=self.additive)

        return tsvlink.data

    def fpbp(self, x_dyn):
        """
        Fused forward + back projection: computes A.T(A(x_dyn)) frame by frame.

        Multi-GPU path: each worker does FP then immediately BP on the same frame
        without sending the projection back to the parent.  This avoids accumulating
        K × vol_size results (e.g. 20 × 504 MB = 10 GB) in RAM, which is the root
        cause of multi-GPU FP+BP being slower than single-GPU.

        Single-GPU path: falls back to the lazy A.T(A(x_dyn)) chain (unchanged
        behaviour, no extra memory cost).

        Returns a DynamicData over the volume geometry (same shape as x_dyn).
        """
        if not is_dynamic_data(x_dyn):
            raise TypeError("fpbp only supports DynamicData input")

        if self._workers_active:
            T = self._num_bins

            def _get_vol_frame(t):
                return x_dyn.frame_at(t)

            vol_results = self._dispatch_workers('fpbp', _get_vol_frame, T)
            vol_tensors = [torch.from_numpy(r) for r in vol_results]
            return tsd.dynamic_data(self.time_stacked_volume_geometry,
                                    frame_fn=lambda i: vol_tensors[i])

        # Single-GPU: reuse the lazy chain (already memory-efficient)
        return self._bp(self._fp(x_dyn))

    def __repr__(self):
        return (
            f"DynamicOperator("
            f"num_bins={self._num_bins}, "
            f"domain_shape={self.domain_shape}, "
            f"range_shape={self.range_shape})"
        )

    def transpose(self):
        return self._transpose

    def __call__(self, volume, out=None):
        return self._fp(volume, out)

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
        sub_op._num_bins = stop - start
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
        sub_op._device = self._device
        sub_op._parent = self
        sub_op._transpose = DynamicBackprojectionOperator(sub_op)
        return sub_op

    def _coerce_range_shape(self, data):
        target = tuple(self.range_shape)
        if len(target) != 4:
            raise ValueError(
                f"{self.__class__.__name__} expects 4D range_shape; got {target}"
            )

        num_bins_exp, det_rows_exp, bin_size_exp, det_cols_exp = target

        if tuple(data.shape) == target:
            return data

        expected_size = int(np.prod(target))
        actual_size   = int(np.prod(data.shape))

        if data.ndim == 1 and actual_size == expected_size:
            return data.reshape(target)

        if data.ndim == 3:
            det_rows, nproj_total, det_cols = data.shape

            if det_rows != det_rows_exp:
                raise ValueError(
                    f"{self.__class__.__name__}._coerce_range: det_rows={det_rows} "
                    f"!= det_rows_exp={det_rows_exp}"
                )
            if det_cols != det_cols_exp:
                raise ValueError(
                    f"{self.__class__.__name__}._coerce_range: det_cols={det_cols} "
                    f"!= det_cols_exp={det_cols_exp}"
                )
            if nproj_total % num_bins_exp != 0:
                raise ValueError(
                    f"{self.__class__.__name__}._coerce_range: cannot split "
                    f"{nproj_total} projections into {num_bins_exp} bins"
                )
            bin_size = nproj_total // num_bins_exp
            if bin_size != bin_size_exp:
                raise ValueError(
                    f"{self.__class__.__name__}._coerce_range: inferred Vpb={bin_size} "
                    f"!= expected {bin_size_exp}"
                )
            data = data.reshape(det_rows_exp, num_bins_exp, bin_size_exp, det_cols_exp)
            if isinstance(data, torch.Tensor):
                data = data.permute(1, 0, 2, 3).contiguous()
            else:
                data = np.transpose(data, (1, 0, 2, 3))

            if tuple(data.shape) != target:
                raise ValueError(
                    f"{self.__class__.__name__}._coerce_range: after reshape "
                    f"got {tuple(data.shape)}, expected {target}"
                )
            return data

        raise ValueError(
            f"{self.__class__.__name__}._coerce_range: cannot coerce input of shape "
            f"{tuple(data.shape)} (size {actual_size}) to {target} (size {expected_size})"
        )

    def _coerce_domain_shape(self, vol):
        target = tuple(self.domain_shape)
        if len(target) < 2:
            raise ValueError(
                f"{self.__class__.__name__} expects domain_shape with time first, got {target}"
            )

        num_bins_exp  = target[0]
        spatial_shape = target[1:]

        if tuple(vol.shape) == target:
            return vol

        expected_size = int(np.prod(target))
        actual_size   = int(np.prod(vol.shape))

        if vol.ndim == 1 and actual_size == expected_size:
            return vol.reshape(target)

        if vol.ndim == len(target):
            last_dim     = vol.shape[-1]
            first_dim    = vol.shape[0]
            middle_shape = tuple(vol.shape[1:])

            if last_dim == num_bins_exp and tuple(vol.shape[:-1]) == spatial_shape:
                permute_order = (vol.ndim - 1,) + tuple(range(0, vol.ndim - 1))
                if isinstance(vol, torch.Tensor):
                    vol = vol.permute(*permute_order).contiguous()
                else:
                    vol = np.transpose(vol, permute_order)
                if tuple(vol.shape) != target:
                    raise ValueError(
                        f"{self.__class__.__name__}._coerce_domain: after permute "
                        f"got {tuple(vol.shape)}, expected {target}"
                    )
                return vol

            if first_dim == num_bins_exp and middle_shape == spatial_shape:
                return vol

        if (
            vol.ndim == len(target) - 1
            and vol.shape[0] == num_bins_exp
            and spatial_shape[0] == 1
            and spatial_shape[1:] == vol.shape[1:]
        ):
            if isinstance(vol, torch.Tensor):
                return vol.unsqueeze(1)
            else:
                return np.expand_dims(vol, axis=1)

        raise ValueError(
            f"{self.__class__.__name__}._coerce_domain: cannot coerce input of shape "
            f"{tuple(vol.shape)} (size {actual_size}) to {target} (size {expected_size})."
        )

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
        return self._num_bins


class DynamicBackprojectionOperator:
    """Adjoint operator (backprojection) for dynamic tomography."""

    def __init__(self, parent):
        super(DynamicBackprojectionOperator, self).__init__()
        self.parent = parent

    def __call__(self, projection, out=None):
        return self.parent._bp(projection, out)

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
        return lambda y, out=None: self._bp(y, out)

    def _bp(self, y, out=None):
        if isinstance(y, torch.Tensor) and not y.is_contiguous():
            y = y.contiguous()
        return self._op.T(y, out)
