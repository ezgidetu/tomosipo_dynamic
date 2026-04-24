import torch
import tomosipo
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
        # Resolve the active device from the devices argument.
        # For now only the first entry is used (single-GPU mode).
        if devices is None:
            self._device = torch.device('cuda:0')
        elif isinstance(devices, int):
            self._device = torch.device(f'cuda:{devices}')
        else:
            self._device = torch.device(f'cuda:{list(devices)[0]}')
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

    def _fp(self, volume, out=None):
        # --- streaming path: lazy DynamicData output ---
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
        # --- streaming path: lazy DynamicData output ---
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
