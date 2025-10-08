import torch
import tomosipo 
import numpy as np
import tomosipo_dynamic as tsd
from tomosipo import Operator
from tomosipo.Data import Data
from tomosipo_dynamic.DynamicData import DynamicData, is_dynamic_data
from typing import Union
from tomosipo_dynamic.utils import reshape_if_flat

def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)

# TODO: This is temporary! A helper function to go from *_vec to geom. --- RESOLVED and REMOVED
'''
def _from_vec(scan_geometry, i):
    """
    Convert vector geometry (parallel_vec or cone_vec) to scalar geometry
    usable by ASTRA and tomosipo.operator.

    WARNING: Only works for:
      - Perfect circular cone-beam (assumes DSO = DOD = ||src - det|| / 2)
      - Parallel beam with uniform ray direction and known angles
    """
    geom_i = scan_geometry[i]

    if not geom_i.is_vec:
        return geom_i

    try:
        angles = [angle for angle, _ in scan_geometry.projection_angles[i]]
    except (AttributeError, TypeError):
        raise ValueError("Scan geometry does not store angles; cannot convert.")

    det_shape = geom_i.det_shape

    det_u = geom_i.det_u[0] if geom_i.det_u.ndim == 2 else geom_i.det_u
    det_v = geom_i.det_v[0] if geom_i.det_v.ndim == 2 else geom_i.det_v

    det_height = np.linalg.norm(det_v) * det_shape[0]  # vertical (rows)
    det_width = np.linalg.norm(det_u) * det_shape[1]   # horizontal (cols)

    if geom_i.is_parallel:
        return tomosipo.parallel(
            angles=angles,
            shape=det_shape,
            size=(det_height, det_width)
        )

    elif geom_i.is_cone:
        src = geom_i.src_pos[0] if geom_i.src_pos.ndim == 2 else geom_i.src_pos
        det = geom_i.det_pos[0] if geom_i.det_pos.ndim == 2 else geom_i.det_pos
        D = np.linalg.norm(src - det)
        DSO = D / 2
        DOD = D / 2

        return tomosipo.cone(
            angles=angles,
            shape=det_shape,
            size=(det_height, det_width),
            dso=DSO,
            dod=DOD
        )

    else:
        raise TypeError("Unsupported geometry type.")
'''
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
    TODO: option to store operators contiguously? Dict is good for random batches but what about batch consistent sampling?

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
            astra_compat_operators[i] = tomosipo.operator(self.time_stacked_volume_geometry[i], projection_geom, self.voxel_supersampling, self.detector_supersampling, self.additive)
        return astra_compat_operators       

    def _fp(self, volume, out=None):
        # --- streaming path if input is DynamicData ---
        if is_dynamic_data(volume):
            x0 = reshape_if_flat(volume.frame_at(0), self[0].domain_shape)
            vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], x0)

            if out is not None:
                plink0 = tomosipo.link(self.scan_geometry[0], out)
            else:
                plink0 = vlink0.new_empty(self[0].range_shape)  # per-time scan buffer

            def fp_frame_fn(i: int, out_buf=None):
                x_i = reshape_if_flat(volume.frame_at(i), self[i].domain_shape)
                ret = self.astra_compat_operators[i]._fp(x_i, out_buf)
                return ret if ret is not None else out_buf

            out_buf = plink0.data
            frame_fn = (lambda buf: lambda i: fp_frame_fn(i, buf))(out_buf)

            y_dyn = tsd.dynamic_data(self.scan_geometry, frame_fn=frame_fn)
            return y_dyn

        # --- materialized path ---
        volume = reshape_if_flat(volume, self.domain_shape)
        tsvlink = _to_link(self.time_stacked_volume_geometry, volume)

        if out is not None:
            slink = _to_link(self.scan_geometry, out)
        else:
            slink = tsvlink.new_empty(self.range_shape, self.num_bins)

        for i in range(self.num_bins):
            xi = tsvlink.data[..., i]
            ret = self.astra_compat_operators[i]._fp(xi, slink.data[..., i])
            if ret is not None:
                slink.data[..., i] = ret

        return slink.data


    def _bp(self, projection, out=None):
        # --- streaming path if input is DynamicData ---
        if is_dynamic_data(projection):
            y0 = reshape_if_flat(projection.frame_at(0), self[0].range_shape)
            plink0 = tomosipo.link(self.scan_geometry[0], y0)

            if out is not None:
                vlink0 = tomosipo.link(self.time_stacked_volume_geometry[0], out)
            else:
                vlink0 = plink0.new_empty(self[0].domain_shape)  # per-time volume buffer

            def bp_frame_fn(i: int, out_buf=None):
                y_i = reshape_if_flat(projection.frame_at(i), self[i].range_shape)
                ret = self.astra_compat_operators[i]._bp(y_i, out_buf)
                return ret if ret is not None else out_buf

            out_buf = vlink0.data
            frame_fn = (lambda buf: lambda i: bp_frame_fn(i, buf))(out_buf)

            x_dyn = tsd.dynamic_data(self.time_stacked_volume_geometry, frame_fn=frame_fn)
            return x_dyn

        # --- materialized path (arrays or explicit 'out') ---
        projection = reshape_if_flat(projection, self.range_shape)
        slink = _to_link(self.scan_geometry, projection)

        if out is not None:
            tsvlink = _to_link(self.time_stacked_volume_geometry, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, self.num_bins)

        for i in range(self.num_bins):
            yi = slink.data[..., i]
            ret = self.astra_compat_operators[i]._bp(yi, tsvlink.data[..., i])
            if ret is not None:
                tsvlink.data[..., i] = ret

        return tsvlink.data


    def __call__(self, volume):
        return self._fp(volume)

    def transpose(self):
        return self._transpose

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
        #self.shape = (parent.shape[1], parent.shape[0])

    def __call__(self, projection):
        return self.parent._bp(projection)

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