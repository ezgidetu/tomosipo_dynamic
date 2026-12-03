from typing import Union

import numpy as np
import torch
import tomosipo
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data

import tomosipo_dynamic as tsd
from tomosipo_dynamic.DynamicData import is_dynamic_data
from tomosipo_dynamic.DynamicOperatorGPUEngine import (
    _room_for_astra, _TiledHostBuffers, _project_tiled, _MultiGpuProjection)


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
                _project_tiled(self._get_operator(i), stage.inp, stage.out, adjoint, self._devices[0])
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

    def _project_multi_gpu(self, data, adjoint=False, callback=None, out=None):
        """Project a whole movie with several GPUs at the same time, see
        _MultiGpuProjection.

        data is a stacked movie (array or tensor) or a DynamicData.  With
        callback, callback(t, frame) receives every output frame and nothing
        is returned. Otherwise the frames are collected into one host tensor,
        which is returned, or copied into out.

        self.last_paths records the GPU and the path that projected each frame,
        as {t: (device, 'double' or 'single' or 'tiled')}.
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")

        # A stacked movie is brought to the (T, ...) layout
        if not is_dynamic_data(data):
            if adjoint:
                data = self._coerce_range_shape(data)
            else:
                data = self._coerce_domain_shape(data)

        job = _MultiGpuProjection(self, data, adjoint, callback)
        self.last_paths = job.paths
        result = job.run()
        if result is None or out is None:
            return result

        # Copy the collected movie into the caller's buffer.
        res = result.to(out.device) if isinstance(out, torch.Tensor) else result.numpy()
        if self.additive:
            out += res
        else:
            out[...] = res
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
