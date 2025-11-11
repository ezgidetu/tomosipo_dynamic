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
                    additive=False):
    """
    Create dynamic tomographic operator as a block of tomographic operators.
    """
    if time_stacked_volume_geometry.num_bins != scan_geometry.num_bins:
        raise ValueError("Volume geometry num_bins does not match scan geometry num_bins.")
    return DynamicOperator(time_stacked_volume_geometry=time_stacked_volume_geometry, 
                           scan_geometry=scan_geometry, 
                           voxel_supersampling=voxel_supersampling, 
                           detector_supersampling=detector_supersampling,
                           additive=additive)

class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.

    """
    def __init__(self, time_stacked_volume_geometry, scan_geometry, voxel_supersampling=1, detector_supersampling=1, additive=False):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry
        self.voxel_supersampling=voxel_supersampling
        self.detector_supersampling=detector_supersampling
        self.additive=additive
    
        self.astra_compat_operators = self._create_operators()     
        self._transpose = DynamicBackprojectionOperator(self)        

    def _create_operators(self):
        astra_compat_operators = {}
        for i in range(self.num_bins):         
            # TODO: temporary conversion from vec to geom:             self.scan_geometry._from_vec(self.scan_geometry, i)
            projection_geom = self.scan_geometry[i] #_from_vec(self.scan_geometry, i)
            astra_compat_operators[i] = tomosipo.operator(self.time_stacked_volume_geometry[i], 
                                                          projection_geom, self.voxel_supersampling, 
                                                          self.detector_supersampling, self.additive)
        return astra_compat_operators
    
    def _fp(self, volume, out=None):
        # --- streaming path if input is DynamicData ---
        if is_dynamic_data(volume):
            x0 = self[0]._coerce_domain_shape(volume.frame_at(0)) #x0 = reshape_if_flat(volume.frame_at(0), self[0].domain_shape)
            vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], x0)

            if out is not None:
                plink0 = tomosipo.link(self.scan_geometry[0], out)
            else:
                plink0 = vlink0.new_empty(self[0].range_shape)  # per-time scan buffer

            def fp_frame_fn(i: int, out_buf=None):
                x_i = self[i]._coerce_domain_shape(volume.frame_at(i))  #x_i = reshape_if_flat(volume.frame_at(i), self[i].domain_shape)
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

        vlinks = []
        plinks = []
        for i in range(self.num_bins):
            xi_view = tsvlink.data[i, ...]
            yi_view = slink.data[i, ...]
            vlinks.append(tomosipo.link(self.time_stacked_volume_geometry[i], xi_view))
            plinks.append(tomosipo.link(self.scan_geometry[i], yi_view))

        for i in range(self.num_bins):
            op = self.astra_compat_operators[i]
            direct_fp(op.astra_projector, vlinks[i], plinks[i], additive=False)

        return slink.data


    def _bp(self, projection, out=None):
        # --- streaming path if input is DynamicData ---
        if is_dynamic_data(projection):           
            y0 = self[0]._coerce_range_shape(projection.frame_at(0)) #y0 = reshape_if_flat(projection.frame_at(0), self[0].range_shape)
            plink0 = tomosipo.link(self.scan_geometry[0], y0)

            if out is not None:
                vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], out)
            else:
                vlink0 = plink0.new_empty(self[0].domain_shape)  # per-time volume buffer

            def bp_frame_fn(i: int, out_buf=None):                
                y_i = self[i]._coerce_range_shape(projection.frame_at(i)) #y_i = reshape_if_flat(projection.frame_at(i), self[i].range_shape)
                ret = self.astra_compat_operators[i]._bp(y_i, out_buf)
                return ret if ret is not None else out_buf

            out_buf = vlink0.data
            frame_fn = (lambda buf: lambda i: bp_frame_fn(i, buf))(out_buf)

            x_dyn = tsd.dynamic_data(self.time_stacked_volume_geometry, frame_fn=frame_fn)
            return x_dyn

        # --- materialized path (arrays or explicit 'out') ---
        projection = self._coerce_range_shape(projection) #projection = reshape_if_flat(projection, self.range_shape)
        slink = _to_link(self.scan_geometry, projection)

        if out is not None:
            tsvlink = _to_link(self.time_stacked_volume_geometry, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, self.num_bins)

        vol_view = tsvlink.data        
        is_torch = isinstance(vol_view, torch.Tensor)
        spatial_shape = vol_view.shape[1:]
        B = self.num_bins
        '''
        for i in range(B):
            op = self.astra_compat_operators[i]

            yi = slink.data[i, ...]
            if isinstance(yi, torch.Tensor) and not yi.is_contiguous():
                yi = yi.contiguous()

            plink = tomosipo.link(op.astra_compat_pg, yi)

            vlink = tomosipo.link(op.astra_compat_vg, vol_view[i, ...])

            direct_bp(op.astra_projector, vlink, plink, additive=op.additive)

        '''
        if is_torch:
            temp = torch.empty(spatial_shape,
                                device=vol_view.device,
                                dtype=torch.float32)
        else:
            temp = np.empty(spatial_shape, dtype=np.float32)

        for i in range(B):
            op = self.astra_compat_operators[i]

            yi = slink.data[i, ...]
            if isinstance(yi, torch.Tensor) and not yi.is_contiguous():
                yi = yi.contiguous()

            plink = tomosipo.link(op.astra_compat_pg, yi)

            if is_torch:
                temp.copy_(vol_view[i, ...])
            else:
                np.copyto(temp, vol_view[i, ...])

            vlink = tomosipo.link(op.astra_compat_vg, temp)

            direct_bp(op.astra_projector, vlink, plink, additive=op.additive)

            if is_torch:
                vol_view[i, ...].copy_(temp)
            else:
                np.copyto(vol_view[i, ...], temp)
        
        return tsvlink.data
    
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
            return self.astra_compat_operators[index]
        elif isinstance(index, slice):
            return DynamicOperator(self.time_stacked_volume_geometry[index], self.scan_geometry[index], self.voxel_supersampling, self.detector_supersampling, self.additive)
        else:
            raise TypeError("Index must be an integer or a slice")                
       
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

            data = data.reshape(det_rows_exp, bin_size_exp, num_bins_exp, det_cols_exp)
            if isinstance(data, torch.Tensor):                
                data = data.permute(2, 0, 1, 3).contiguous()
            else:            
                data = np.transpose(data, (2, 0, 1, 3))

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
        if self.time_stacked_volume_geometry.num_bins != self.scan_geometry.num_bins:
            raise ValueError("Volume geometry num_bins does not match scan geometry num_bins.")
        return self.time_stacked_volume_geometry.num_bins
    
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