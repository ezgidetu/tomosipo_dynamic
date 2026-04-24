import torch
import tomosipo
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor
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


def dynamicoperator(time_stacked_volume_geometry,
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1,
                    additive=False,
                    devices=None):
    """
    Create dynamic tomographic operator as a block of tomographic operators.

    devices: int, list of ints, or None.
        Specifies which CUDA device(s) to use.
        None or a single int → single-GPU mode.
        A list of ints → multi-GPU mode: frames are round-robin assigned to
        devices and executed in parallel via a ThreadPoolExecutor.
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

    # Per-GPU lock registry (class-level so different operator instances share them).
    # ASTRA's per-GPU workspace is not re-entrant: concurrent calls on the SAME
    # device must be serialised.  Calls on DIFFERENT devices are safe to run in
    # parallel (empirically verified with ASTRA 2.4.1 and per-GPU locks).
    _GPU_LOCKS: dict = {}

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

        # Serialises lazy operator creation so that concurrent worker threads
        # cannot call tomosipo.operator() simultaneously (not thread-safe).
        self._op_creation_lock = threading.Lock()

        # Multi-GPU thread pool (only when more than one device requested)
        if len(self._devices) > 1:
            n = len(self._devices)
            # Ensure per-GPU locks exist for every device we will use.
            for dev_id in self._devices:
                if dev_id not in DynamicOperator._GPU_LOCKS:
                    DynamicOperator._GPU_LOCKS[dev_id] = threading.Lock()
            self._pool = ThreadPoolExecutor(max_workers=n)
        else:
            self._pool = None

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
        """Return the projector for frame i, creating it lazily if needed.

        Thread-safe: uses a per-instance lock and double-checked locking so
        that concurrent pool workers serialise operator creation (ASTRA's
        constructor is not re-entrant) while incurring no lock overhead once
        all operators have been built.
        """
        if i not in self.astra_compat_operators:
            dev_id = self._devices[i % len(self._devices)]
            with self._op_creation_lock:
                if i not in self.astra_compat_operators:
                    with torch.cuda.device(dev_id):
                        self.astra_compat_operators[i] = self._create_single_operator(i)
        return self.astra_compat_operators[i]

    def __del__(self):
        if getattr(self, '_pool', None) is not None:
            self._pool.shutdown(wait=False)

    @staticmethod
    def _to_pinned_float32(x):
        """Convert x to a pinned float32 CPU tensor for fast DMA H2D transfer."""
        if isinstance(x, torch.Tensor):
            if x.is_cuda:
                return x  # already on GPU, caller moves to target device
            t = x if x.dtype == torch.float32 else x.float()
            return t if t.is_pinned() else t.pin_memory()
        arr = np.asarray(x, dtype=np.float32)
        return torch.as_tensor(arr).pin_memory()

    def _fp_one_frame(self, volume, t):
        dev_id = self._devices[t % len(self._devices)]
        dev = f'cuda:{dev_id}'
        x_t = self._to_pinned_float32(volume.frame_at(t))
        x_t = x_t.to(dev, non_blocking=True)
        with DynamicOperator._GPU_LOCKS[dev_id]:
            result = self._get_operator(t)._fp(x_t)
        return result.cpu()

    def _bp_one_frame(self, projection, t):
        dev_id = self._devices[t % len(self._devices)]
        dev = f'cuda:{dev_id}'
        y_t = self._to_pinned_float32(projection.frame_at(t))
        y_t = y_t.to(dev, non_blocking=True)
        with DynamicOperator._GPU_LOCKS[dev_id]:
            result = self._get_operator(t)._bp(y_t)
        return result.cpu()

    def _fpbp_one_frame(self, volume, t):
        """FP then immediately BP on the same GPU — proj never leaves the device."""
        dev_id = self._devices[t % len(self._devices)]
        dev = f'cuda:{dev_id}'
        x_t = self._to_pinned_float32(volume.frame_at(t))
        x_t = x_t.to(dev, non_blocking=True)
        with DynamicOperator._GPU_LOCKS[dev_id]:
            y_t = self._get_operator(t)._fp(x_t)
            result = self._get_operator(t)._bp(y_t)
        return result.cpu()

    def fpbp(self, volume):
        """Fused A.T(A(x)): FP and BP computed per-frame on the same GPU.
        Projection data never leaves the device, halving PCIe traffic vs
        separate A(x) + A.T(y) calls.  Single-GPU falls back to lazy chain.
        """
        if not is_dynamic_data(volume) or self._pool is None:
            return self._bp(self._fp(volume))
        futures = {t: self._pool.submit(self._fpbp_one_frame, volume, t)
                   for t in range(self._num_bins)}
        return tsd.dynamic_data(self.time_stacked_volume_geometry,
                                frame_fn=lambda i: futures[i].result())

    def _fp(self, volume, out=None):
        # --- multi-GPU streaming path: parallel dispatch via thread pool ---
        if is_dynamic_data(volume) and self._pool is not None:
            # GPU futures are submitted lazily on the first frame_at() call so
            # that _bp can detect _fpbp_source and redirect to fpbp() before
            # any FP work is enqueued.
            futures = {}
            submit_lock = threading.Lock()

            def _ensure_submitted():
                with submit_lock:
                    if not futures:
                        for t in range(self._num_bins):
                            futures[t] = self._pool.submit(self._fp_one_frame, volume, t)

            result = tsd.dynamic_data(self.scan_geometry,
                                      frame_fn=lambda i: (_ensure_submitted(),
                                                          futures[i].result())[1])
            result._fpbp_source = (self, volume)
            return result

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
        # --- multi-GPU streaming path: parallel dispatch via thread pool ---
        if is_dynamic_data(projection) and self._pool is not None:
            # Auto-fuse: if projection came from our own _fp on this operator,
            # redirect to fpbp() so proj never leaves the GPU.
            src = getattr(projection, '_fpbp_source', None)
            if src is not None and src[0] is self:
                return self.fpbp(src[1])
            futures = {}
            submit_lock = threading.Lock()

            def _ensure_submitted():
                with submit_lock:
                    if not futures:
                        for t in range(self._num_bins):
                            futures[t] = self._pool.submit(self._bp_one_frame, projection, t)

            return tsd.dynamic_data(self.time_stacked_volume_geometry,
                                    frame_fn=lambda i: (_ensure_submitted(),
                                                        futures[i].result())[1])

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

    def map_frames(self, fn, frames):
        """
        Call fn(t) for each t in frames.
        Multi-GPU: dispatched in parallel via the thread pool.
        Single-GPU: sequential.
        Returns dict {t: result}.
        """
        if self._pool is not None:
            futures = {t: self._pool.submit(fn, t) for t in frames}
            return {t: futures[t].result() for t in frames}
        return {t: fn(t) for t in frames}

    def map_frames_per_device(self, fn, frames):
        """
        Call fn(t) for each t in frames, guaranteeing that frames assigned
        to the same GPU are processed sequentially (one after the other) in a
        single dedicated thread, while frames on *different* GPUs are processed
        in parallel.

        This is the correct dispatch strategy when fn accesses per-device
        shared state (e.g. a persistent GPU buffer) that must not be touched
        by two threads simultaneously.  Contrast with map_frames, which submits
        every frame independently and can thus run same-GPU frames concurrently.

        Single-GPU / no pool: falls back to sequential (same as map_frames).
        Returns dict {t: result}.
        """
        if self._pool is None:
            return {t: fn(t) for t in frames}

        # Group frames by assigned device (preserving order within each group).
        from collections import defaultdict
        device_groups = defaultdict(list)
        for t in frames:
            dev_id = self._devices[t % len(self._devices)]
            device_groups[dev_id].append(t)

        # Each device group runs in one worker thread; groups run in parallel.
        def _run_group(group):
            return {t: fn(t) for t in group}

        futures = {dev_id: self._pool.submit(_run_group, group)
                   for dev_id, group in device_groups.items()}

        results = {}
        for future in futures.values():
            results.update(future.result())
        return results

    def __getitem__(self, index: Union[int, slice, torch.Tensor]):
        if isinstance(index, torch.Tensor):
            if index.numel() == 1:
                index = int(index.item())
            else:
                raise TypeError("Index must be an int, slice, or scalar torch.Tensor")

        if isinstance(index, int):
            raw_op = self._get_operator(index)
            if self._pool is not None:
                dev_id = self._devices[index % len(self._devices)]
                return LockedTomosipoOperator(raw_op, DynamicOperator._GPU_LOCKS[dev_id])
            return TomosipoOperator(raw_op)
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
        sub_op._pool    = None   # sub-operators run single-GPU
        sub_op._parent  = self
        sub_op._transpose   = DynamicBackprojectionOperator(sub_op)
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


class _LockedAdjoint:
    """Adjoint wrapper that acquires the per-GPU lock around ASTRA backprojection."""
    def __init__(self, op, lock):
        self._op = op    # raw tomosipo operator
        self._lock = lock

    def __call__(self, y, out=None):
        if isinstance(y, torch.Tensor) and not y.is_contiguous():
            y = y.contiguous()
        with self._lock:
            return self._op.T(y, out)


class LockedTomosipoOperator:
    """Like TomosipoOperator but serialises ASTRA calls behind a per-GPU lock.
    Returned by DynamicOperator.__getitem__ in multi-GPU mode so that any
    per-frame function (generate_xt → backward_upstream_grad) automatically
    gets correct locking without knowing about the thread pool.
    """
    def __init__(self, op, lock):
        self._op = op    # raw tomosipo operator
        self._lock = lock

    def __call__(self, x, out=None):
        if isinstance(x, torch.Tensor) and not x.is_contiguous():
            x = x.contiguous()
        with self._lock:
            return self._op(x, out)

    @property
    def T(self):
        return _LockedAdjoint(self._op, self._lock)
