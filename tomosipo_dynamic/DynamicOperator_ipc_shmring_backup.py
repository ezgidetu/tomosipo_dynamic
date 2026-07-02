import os
import torch
import tomosipo
import tomosipo.torch_support  # noqa: F401 — enables torch tensors through tomosipo ops
import numpy as np
import tomosipo_dynamic as tsd
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data
from tomosipo_dynamic.DynamicData import DynamicData, is_dynamic_data
from typing import Union


def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)


def _frame_worker_main(pkg_path, init_args, device,
                       dom_name, dom_shape, rng_name, rng_shape, task_q, result_q):
    """Persistent per-GPU worker for the ring-buffered multi-GPU engine.

    Each worker is a separate PROCESS — independent ASTRA global state, required
    because ASTRA 2.5's BP3D_CUDA and set_gpu_index are not thread-safe.  Workers
    pull tasks ``(slot, frame, adjoint)`` from a SHARED queue (so any free worker
    takes the next frame, giving automatic load balancing) and return ``(slot,
    frame, err)``.  The shared-memory buffers hold only ``R`` slots (a few frames
    in flight), not the whole movie, so an over-sized movie of any length streams
    through a bounded host footprint.

    Per frame the worker tries the fast zero-copy GPULink path and, if the frame
    does not fit the GPU, falls back to ASTRA out-of-core tiling (sticky) — so an
    over-sized frame is tiled on whichever GPU handles it (parallel tiling).
    """
    import sys
    if pkg_path not in sys.path:
        sys.path.insert(0, pkg_path)
    import numpy as np
    import torch
    import astra
    import tomosipo
    from tomosipo.astra import direct_fp, direct_bp
    from multiprocessing.shared_memory import SharedMemory
    from tomosipo_dynamic.DynamicOperator import dynamicoperator

    torch.cuda.set_device(device)
    dev = torch.device(f'cuda:{device}')
    astra.set_gpu_index([device])              # pin to this GPU (avoid 2.5 sub-FP)
    A = dynamicoperator(**init_args, devices=[device])

    dom_shm = SharedMemory(name=dom_name)
    rng_shm = SharedMemory(name=rng_name)
    dom = np.ndarray(dom_shape, dtype=np.float32, buffer=dom_shm.buf)   # (R, *volume)
    rng = np.ndarray(rng_shape, dtype=np.float32, buffer=rng_shm.buf)   # (R, *proj)

    cudart = torch.cuda.cudart()
    pinned = False
    try:
        r1 = cudart.cudaHostRegister(dom.ctypes.data, dom.nbytes, 0)
        r2 = cudart.cudaHostRegister(rng.ctypes.data, rng.nbytes, 0)
        pinned = (int(r1) == 0 and int(r2) == 0)
    except Exception:
        pinned = False

    tiling = False                             # sticky: set once a frame is too big
    while True:
        msg = task_q.get()
        if msg is None:                        # shutdown
            if pinned:
                try:
                    cudart.cudaHostUnregister(dom.ctypes.data)
                    cudart.cudaHostUnregister(rng.ctypes.data)
                except Exception:
                    pass
            break
        r, t, adjoint = msg
        err = None
        try:
            op = A._get_operator(t)
            done = False
            if not tiling:
                try:                           # fast zero-copy GPULink (frame fits)
                    if adjoint:
                        x = torch.from_numpy(rng[r]).to(dev)
                        o = torch.empty(op.domain_shape, device=dev, dtype=torch.float32)
                        op._bp(x, o); torch.from_numpy(dom[r]).copy_(o)
                    else:
                        x = torch.from_numpy(dom[r]).to(dev)
                        o = torch.empty(op.range_shape, device=dev, dtype=torch.float32)
                        op._fp(x, o); torch.from_numpy(rng[r]).copy_(o)
                    done = True
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    tiling = True              # frame exceeds this GPU -> tile it
            if not done:
                # Out-of-core: ASTRA tiles the host frame in slabs on THIS GPU,
                # writing straight into the slot's shared buffer.
                vlink = tomosipo.link(A.time_stacked_volume_geometry[t],
                                      torch.from_numpy(dom[r]))
                plink = tomosipo.link(A.scan_geometry[t],
                                      torch.from_numpy(rng[r]))
                if adjoint:
                    direct_bp(op.astra_projector, vlink, plink, additive=A.additive)
                else:
                    direct_fp(op.astra_projector, vlink, plink, additive=False)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
        result_q.put((r, t, err))


def dynamicoperator(time_stacked_volume_geometry,
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1,
                    additive=False,
                    devices=None):
    """
    Create dynamic tomographic operator as a block of tomographic operators.

    devices: int, list of ints, or None.
        Which CUDA device(s) to use.  None or a single int → single-GPU (frames
        that fit run zero-copy; a host-resident frame larger than the GPU streams
        out of core via ASTRA tiling).  A list of ints → standalone inter-frame
        multi-GPU: whole frames are distributed across the GPUs, one persistent
        worker process per device.  The list is also read as metadata by the
        frame-parallel engine in ``tsd_algorithms``.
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

    Multi-GPU parallelism is handled by TSDAlgorithm.update_batch via
    persistent worker processes (one per GPU).  This class itself always
    runs single-GPU sequential operations so that it is safe to use inside
    a worker process without any locking.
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

        # Normalise device list
        if devices is None:
            self._devices = [0]
        elif isinstance(devices, int):
            self._devices = [devices]
        else:
            self._devices = list(devices)

        self._device = torch.device(f'cuda:{self._devices[0]}')

        self._transpose = DynamicBackprojectionOperator(self)

    def get_init_args(self):
        """Return picklable kwargs for reconstructing this operator in a worker process.

        Workers call ``dynamicoperator(**A.get_init_args(), devices=[device_id])``
        to create an equivalent single-GPU operator in their own CUDA context.
        All returned values are pure Python / numpy — safe to pickle with spawn.
        """
        return {
            'time_stacked_volume_geometry': self.time_stacked_volume_geometry,
            'scan_geometry': self.scan_geometry,
            'voxel_supersampling': self.voxel_supersampling,
            'detector_supersampling': self.detector_supersampling,
            'additive': self.additive,
        }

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

        Safe for single-threaded use (one operator per worker process).
        """
        if i not in self.astra_compat_operators:
            dev_id = self._devices[i % len(self._devices)]
            with torch.cuda.device(dev_id):
                self.astra_compat_operators[i] = self._create_single_operator(i)
        return self.astra_compat_operators[i]

    def _fp(self, volume, out=None):
        # standalone multi-GPU: distribute whole frames over GPUs through the ring
        # (tensor or streaming DynamicData input; frames pulled on demand).
        if len(self._devices) > 1:
            return self.stream(volume, adjoint=False, out=out)

        # --- single-GPU streaming path: lazy DynamicData output ---
        if is_dynamic_data(volume):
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
        # standalone multi-GPU: distribute whole frames over GPUs through the ring.
        if len(self._devices) > 1:
            return self.stream(projection, adjoint=True, out=out)

        # --- single-GPU streaming path: lazy DynamicData output ---
        if is_dynamic_data(projection):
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

    # ------------------------------------------------------------------
    # Standalone multi-GPU engine (devices=[list]).  Frames are streamed through
    # a bounded RING of shared-memory slots (only a few frames in flight, not the
    # whole movie), pulled by one persistent worker PROCESS per GPU from a shared
    # work queue (which load-balances automatically).  Processes — not threads —
    # are mandatory on ASTRA 2.5 (BP3D_CUDA / set_gpu_index are not thread-safe).
    # Each worker uses the zero-copy GPULink path and falls back to out-of-core
    # tiling for a frame too big for its GPU, so an over-sized movie of any length
    # distributes and tiles within a host footprint bounded by the ring (which is
    # sized to fit /dev/shm).
    #
    # (ASTRA-native intra-frame volume splitting is NOT used: it replicates the
    # whole volume on every device, so it neither saves memory nor fits an
    # over-sized frame, and is slower than out-of-core tiling.)
    # ------------------------------------------------------------------

    def _ensure_ring_pool(self):
        pool = getattr(self, '_ring_pool', None)
        if pool is not None:
            return pool
        import multiprocessing as mp
        from multiprocessing.shared_memory import SharedMemory
        ctx = mp.get_context('spawn')
        pkg_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        init_args = self.get_init_args()
        devices = self._devices
        per = self._get_operator(0)
        dshape = tuple(per.domain_shape)
        rshape = tuple(per.range_shape)
        frame_bytes = (int(np.prod(dshape)) + int(np.prod(rshape))) * 4
        # Ring size: enough slots to keep every GPU busy, capped so the ring fits
        # in /dev/shm (a few frames in flight, NOT the whole movie).
        try:
            st = os.statvfs('/dev/shm')
            shm_free = st.f_bavail * st.f_frsize
        except Exception:
            shm_free = 8 * 1024 ** 3
        R = max(1, min(2 * len(devices), self._num_bins,
                       int(shm_free * 0.8 // frame_bytes)))
        dom_shape = (R,) + dshape
        rng_shape = (R,) + rshape
        dom_shm = SharedMemory(create=True, size=int(np.prod(dom_shape)) * 4)
        rng_shm = SharedMemory(create=True, size=int(np.prod(rng_shape)) * 4)
        task_q, result_q = ctx.Queue(), ctx.Queue()   # shared by all workers
        procs = []
        for dev in devices:
            p = ctx.Process(target=_frame_worker_main,
                            args=(pkg_path, init_args, dev,
                                  dom_shm.name, dom_shape, rng_shm.name, rng_shape,
                                  task_q, result_q),
                            daemon=True)
            p.start()
            procs.append(p)
        pool = {'R': R, 'dom_shm': dom_shm, 'rng_shm': rng_shm,
                'dom_shape': dom_shape, 'rng_shape': rng_shape,
                'task_q': task_q, 'result_q': result_q, 'procs': procs}
        self._ring_pool = pool
        return pool

    def _close_ring_pool(self):
        pool = getattr(self, '_ring_pool', None)
        if not pool:
            return
        for _ in pool['procs']:
            try:
                pool['task_q'].put(None)
            except Exception:
                pass
        for p in pool['procs']:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        for key in ('dom_shm', 'rng_shm'):
            try:
                pool[key].close(); pool[key].unlink()
            except Exception:
                pass
        self._ring_pool = None

    def _frame_getter(self, data, adjoint):
        """Return f(t) -> a host float32 numpy frame, from a tensor or DynamicData."""
        if is_dynamic_data(data):
            def f(t):
                ft = data.frame_at(t)
                return (ft.detach().cpu().numpy() if isinstance(ft, torch.Tensor)
                        else np.asarray(ft, dtype=np.float32))
            return f
        data = (self._coerce_range_shape(data) if adjoint
                else self._coerce_domain_shape(data))
        arr = (data.detach().cpu().numpy() if isinstance(data, torch.Tensor)
               else np.asarray(data, dtype=np.float32)).astype(np.float32, copy=False)
        return lambda t: arr[t]

    def stream(self, data, adjoint=False, sink=None, out=None):
        """Project a whole movie across GPUs through the ring.  ``data`` is a
        materialized tensor or a streaming DynamicData.  If ``sink`` is given it
        is called ``sink(t, frame)`` per output frame (a view into a ring slot,
        valid only until the next frame), and nothing is returned, so an over-
        sized movie's output never has to be held; otherwise the full result is
        collected and returned as a host tensor."""
        pool = self._ensure_ring_pool()
        R = pool['R']
        dom = np.ndarray(pool['dom_shape'], dtype=np.float32, buffer=pool['dom_shm'].buf)
        rng = np.ndarray(pool['rng_shape'], dtype=np.float32, buffer=pool['rng_shm'].buf)
        in_ring = rng if adjoint else dom
        out_ring = dom if adjoint else rng
        T = self._num_bins
        get = self._frame_getter(data, adjoint)

        result = None
        if sink is None:
            per = self._get_operator(0)
            oshape = per.domain_shape if adjoint else per.range_shape
            result = torch.empty((T,) + tuple(oshape), dtype=torch.float32)

            def sink(t, fr):
                result[t] = torch.from_numpy(fr)

        task_q, result_q = pool['task_q'], pool['result_q']
        free = list(range(R))
        nxt = 0
        done = 0
        while done < T:
            while free and nxt < T:                   # keep the ring full
                r = free.pop()
                in_ring[r] = get(nxt)                  # write frame into the slot
                task_q.put((r, nxt, adjoint))
                nxt += 1
            r, t, err = result_q.get()                 # a worker finished a slot
            if err is not None:
                raise RuntimeError(f"multi-GPU worker (frame {t}): {err}")
            sink(t, out_ring[r])                        # consume before reusing slot
            free.append(r)
            done += 1

        if result is None:
            return None
        if out is not None and isinstance(out, torch.Tensor):
            out.copy_(result.to(out.device)); return out
        return result

    def __del__(self):
        try:
            self._close_ring_pool()
        except Exception:
            pass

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

    def device_for(self, t):
        """Return the CUDA device string assigned to frame t."""
        return f'cuda:{self._devices[t % len(self._devices)]}'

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
        sub_op._devices = self._devices
        sub_op._device  = self._device
        sub_op._transpose = DynamicBackprojectionOperator(sub_op)
        return sub_op

    def _coerce_range_shape(self, data):
        T, R, P, C = self.range_shape
        if tuple(data.shape) == (T, R, P, C):
            return data
        if data.ndim == 1:
            return data.reshape(T, R, P, C)
        if data.ndim == 3:  # (R, T*P, C) → (T, R, P, C)
            data = data.reshape(R, T, P, C)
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
