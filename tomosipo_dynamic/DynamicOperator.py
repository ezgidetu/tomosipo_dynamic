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


def _normalize_devices(devices):
    """Normalize the devices argument to a list of ints, or None."""
    if devices is None:
        return None
    if isinstance(devices, int):
        return [devices]
    devs = list(devices)
    if not devs:
        return None
    return devs


def dynamicoperator(time_stacked_volume_geometry,
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1,
                    additive=False,
                    devices=None):
    """
    Create dynamic tomographic operator as a block of tomographic operators.
    """
    if time_stacked_volume_geometry.num_bins != scan_geometry.num_bins:
        raise ValueError("Volume geometry num_bins does not match scan geometry num_bins.")
    return DynamicOperator(time_stacked_volume_geometry=time_stacked_volume_geometry,
                           scan_geometry=scan_geometry,
                           voxel_supersampling=voxel_supersampling,
                           detector_supersampling=detector_supersampling,
                           additive=additive,
                           devices=devices)

class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.

    """
    def __init__(self, time_stacked_volume_geometry, scan_geometry, voxel_supersampling=1, detector_supersampling=1, additive=False, devices=None):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry
        self.voxel_supersampling = voxel_supersampling
        self.detector_supersampling = detector_supersampling
        self.additive = additive
        self._num_bins = time_stacked_volume_geometry.num_bins
        self._devices = _normalize_devices(devices)

        self.astra_compat_operators = self._create_operators()
        self._transpose = DynamicBackprojectionOperator(self)

    def _create_operators(self):
        astra_compat_operators = {}
        for i in range(self._num_bins):
            projection_geom = self.scan_geometry[i]
            if self._devices is not None:
                dev_id = self._devices[i % len(self._devices)]
                with torch.cuda.device(dev_id):
                    astra_compat_operators[i] = tomosipo.operator(
                        self.time_stacked_volume_geometry[i],
                        projection_geom,
                        self.voxel_supersampling,
                        self.detector_supersampling,
                        self.additive,
                    )
            else:
                astra_compat_operators[i] = tomosipo.operator(
                    self.time_stacked_volume_geometry[i],
                    projection_geom,
                    self.voxel_supersampling,
                    self.detector_supersampling,
                    self.additive,
                )
        return astra_compat_operators

    def device_for(self, t):
        """Return the torch.device for frame t, or None if no device list was given."""
        if self._devices is None:
            return None
        return torch.device(f"cuda:{self._devices[t % len(self._devices)]}")

    # ------------------------------------------------------------------
    # Private multi-GPU helpers
    # ------------------------------------------------------------------

    def _build_device_groups(self):
        """Map GPU id → list of frame indices assigned to it."""
        groups = {}
        for i in range(self._num_bins):
            dev_id = self._devices[i % len(self._devices)]
            groups.setdefault(dev_id, []).append(i)
        return groups

    @staticmethod
    def _to_device_tensor(x, target_dev, copy=False):
        """Move x (tensor or numpy) to target_dev as contiguous float32.

        copy=True forces a clone even when x is already on target_dev —
        needed when ASTRA will write into the result in-place (BP output buf).
        """
        if isinstance(x, torch.Tensor):
            moved = x.to(target_dev)
            if copy and moved.data_ptr() == x.data_ptr():
                moved = moved.clone()
            return moved if moved.is_contiguous() else moved.contiguous()
        return torch.as_tensor(np.array(x, dtype=np.float32), device=target_dev)

    @staticmethod
    def _dispatch_parallel(worker, device_groups):
        """Run worker(dev_id, indices) in one thread per device group."""
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(device_groups)) as pool:
            futures = [pool.submit(worker, dev_id, indices)
                       for dev_id, indices in device_groups.items()]
            for f in futures:
                f.result()

    @staticmethod
    def _gather_to_link(bufs, link_data):
        """Copy per-device result buffers back into link_data (tensor or numpy)."""
        for i, buf in enumerate(bufs):
            if isinstance(link_data, torch.Tensor):
                link_data[i].copy_(buf)
            else:
                link_data[i][:] = buf.cpu().numpy()

    # ------------------------------------------------------------------

    def _fp(self, volume, out=None):
        # --- streaming path, multi-GPU eager parallel ---
        if is_dynamic_data(volume) and self._devices is not None:
            device_groups = self._build_device_groups()
            if len(device_groups) > 1:
                results = [None] * self._num_bins

                def worker_fp_stream(dev_id, indices):
                    with torch.cuda.device(dev_id):
                        target_dev = torch.device(f"cuda:{dev_id}")
                        for i in indices:
                            results[i] = self.astra_compat_operators[i]._fp(
                                self._to_device_tensor(volume.frame_at(i), target_dev)
                            )

                self._dispatch_parallel(worker_fp_stream, device_groups)
                return tsd.dynamic_data(self.scan_geometry, frame_fn=lambda i: results[i])
            # single device group: fall through to memory-efficient lazy path

        # --- streaming path, single-GPU lazy ---
        if is_dynamic_data(volume):
            x0    = volume.frame_at(0)
            vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], x0)

            if out is not None:
                plink0 = tomosipo.link(self.scan_geometry[0], out)
            else:
                # allocate a single-frame projection buffer
                per_frame_range_shape = self.astra_compat_operators[0].range_shape
                plink0 = vlink0.new_empty(per_frame_range_shape)

            def fp_frame_fn(i: int, out_buf=None):
                x_i = volume.frame_at(i)
                ret = self.astra_compat_operators[i]._fp(x_i, out_buf)
                return ret if ret is not None else out_buf

            out_buf = plink0.data
            frame_fn = (lambda buf: lambda i: fp_frame_fn(i, buf))(out_buf)

            y_dyn = tsd.dynamic_data(self.scan_geometry, frame_fn=frame_fn)
            return y_dyn

        # --- materialized path ---
        volume = self._coerce_domain_shape(volume)  #volume = reshape_if_flat(volume, self.domain_shape)
        tsvlink = _to_link(self.time_stacked_volume_geometry, volume)

        if out is not None:
            slink = _to_link(self.scan_geometry, out)
        else:
            slink = tsvlink.new_empty(self.range_shape, self.num_bins)

        if self._devices is not None:
            device_groups = self._build_device_groups()
            xi_bufs = [self._to_device_tensor(tsvlink.data[i], self.device_for(i))
                       for i in range(self._num_bins)]
            yi_bufs = [torch.empty(slink.data[i].shape,
                                   device=self.device_for(i), dtype=torch.float32)
                       for i in range(self._num_bins)]

            def worker_fp_mat(dev_id, indices):
                with torch.cuda.device(dev_id):
                    for i in indices:
                        vl = tomosipo.link(self.time_stacked_volume_geometry[i], xi_bufs[i])
                        pl = tomosipo.link(self.scan_geometry[i], yi_bufs[i])
                        direct_fp(self.astra_compat_operators[i].astra_projector,
                                  vl, pl, additive=False)

            self._dispatch_parallel(worker_fp_mat, device_groups)
            self._gather_to_link(yi_bufs, slink.data)
            return slink.data

        # Single-GPU sequential path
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
            op = self.astra_compat_operators[i]
            direct_fp(op.astra_projector, vlinks[i], plinks[i], additive=False)

        return slink.data


    def _bp(self, projection, out=None):
        # --- streaming path, multi-GPU eager parallel ---
        if is_dynamic_data(projection) and self._devices is not None:
            device_groups = self._build_device_groups()
            if len(device_groups) > 1:
                results = [None] * self._num_bins

                def worker_bp_stream(dev_id, indices):
                    with torch.cuda.device(dev_id):
                        target_dev = torch.device(f"cuda:{dev_id}")
                        for i in indices:
                            results[i] = self.astra_compat_operators[i]._bp(
                                self._to_device_tensor(projection.frame_at(i), target_dev)
                            )

                self._dispatch_parallel(worker_bp_stream, device_groups)
                return tsd.dynamic_data(self.time_stacked_volume_geometry,
                                        frame_fn=lambda i: results[i])
            # single device group: fall through to memory-efficient lazy path

        # --- streaming path, single-GPU lazy ---
        if is_dynamic_data(projection):
            # frame_at(i) already yields a single-frame tensor of (det_rows, bin_size, det_cols)
            y0    = projection.frame_at(0)
            plink0 = tomosipo.link(self.scan_geometry[0], y0)

            if out is not None:
                vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], out)
            else:
                # allocate a single-frame volume buffer
                per_frame_domain_shape = self.astra_compat_operators[0].domain_shape
                vlink0 = plink0.new_empty(per_frame_domain_shape)

            def bp_frame_fn(i: int, out_buf=None):
                y_i = projection.frame_at(i)
                ret = self.astra_compat_operators[i]._bp(y_i, out_buf)
                return ret if ret is not None else out_buf

            out_buf = vlink0.data
            frame_fn = (lambda buf: lambda i: bp_frame_fn(i, buf))(out_buf)

            x_dyn = tsd.dynamic_data(self.time_stacked_volume_geometry, frame_fn=frame_fn)
            return x_dyn

        # --- materialized path (arrays or explicit 'out') ---
        projection = self._coerce_range_shape(projection)
        slink = _to_link(self.scan_geometry, projection)

        if out is not None:
            tsvlink = _to_link(self.time_stacked_volume_geometry, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, self._num_bins)

        if self._devices is not None:
            device_groups = self._build_device_groups()
            yi_bufs = [self._to_device_tensor(slink.data[i], self.device_for(i))
                       for i in range(self._num_bins)]
            # copy=True: ASTRA writes into xi_bufs[i]; must not alias tsvlink.
            xi_bufs = [self._to_device_tensor(tsvlink.data[i], self.device_for(i), copy=True)
                       for i in range(self._num_bins)]

            def worker_bp_mat(dev_id, indices):
                with torch.cuda.device(dev_id):
                    for i in indices:
                        pl = tomosipo.link(self.scan_geometry[i], yi_bufs[i])
                        vl = tomosipo.link(self.time_stacked_volume_geometry[i], xi_bufs[i])
                        direct_bp(self.astra_compat_operators[i].astra_projector,
                                  vl, pl, additive=self.additive)

            self._dispatch_parallel(worker_bp_mat, device_groups)
            self._gather_to_link(xi_bufs, tsvlink.data)
            return tsvlink.data

        # Single-GPU sequential path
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
            op = self.astra_compat_operators[i]
            direct_bp(op.astra_projector, vlinks[i], plinks[i], additive=self.additive)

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
            #return self.astra_compat_operators[index]
            return TomosipoOperator(self.astra_compat_operators[index],
                                    device=self.device_for(index))
        elif isinstance(index, slice):
            start, stop, step = index.indices(self.num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            return self._create_sub_operator(start, stop)
        else:
            raise TypeError("Index must be an integer or a slice")                
        

    def _create_sub_operator(self, start, stop):
        """
        Create a sub-operator for bins [start:stop].
        """
        sub_op = DynamicOperator.__new__(DynamicOperator)
        
        sub_op._num_bins = stop - start
        sub_op.astra_compat_operators = {i: self.astra_compat_operators[start + i]
                                         for i in range(stop - start)}
        sub_op.time_stacked_volume_geometry = self.time_stacked_volume_geometry[start:stop]
        sub_op.scan_geometry = self.scan_geometry[start:stop]
        sub_op.voxel_supersampling = self.voxel_supersampling
        sub_op.detector_supersampling = self.detector_supersampling
        sub_op.additive = self.additive
        sub_op._devices = self._devices
        sub_op._parent = self

        sub_op._transpose = DynamicBackprojectionOperator(sub_op)
               
        return sub_op
    
    def _coerce_range_shape(self, data):
        target = tuple(self.range_shape)
        if len(target) != 4:
            raise ValueError(
                f"{self.__class__.__name__} expects 4D range_shape (det_rows, bin_size, det_cols, num_bins); got {target}"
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
                f"{self.__class__.__name__} expects domain_shape with time last, "
                f"got {target}"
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
            last_dim  = vol.shape[-1]
            first_dim = vol.shape[0]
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
    """
    Adjoint operator (backprojection) for dynamic tomography.
    """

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
    def __init__(self, op, device=None):
        self._op = op
        self._device = device

    @property
    def device(self):
        """The torch.device this operator's projector lives on, or None."""
        return self._device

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