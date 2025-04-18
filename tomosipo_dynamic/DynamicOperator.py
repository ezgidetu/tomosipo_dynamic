import astra
import torch
import numpy as np
import tomosipo_dynamic as tsd
import tomosipo as ts   # just for ts.data! Will be removed
from tomosipo import Operator
from tomosipo.Data import Data
from tomosipo.Operator import to_astra_compatible_operator_geometry
from tomosipo.astra import (
    create_astra_projector,
    direct_fp,
    direct_bp,
)
from typing import Union

def to_astra_compatible_dynamic_operator_geometry(tsvg, sg):
    """
    Convert volume and scan geometries to ASTRA-compatible versions.
    
    Parameters
    ----------
    tsvg : TimeStackedVolumeGeometry
        The volume geometry containing multiple time frames.
    sg : ScanGeometry
        The scan geometry containing projection geometries over time.

    Returns
    -------
    tuple
        ASTRA-compatible volume geometry and scan geometry.
    """
    converted_tsvg = tsvg.__class__.__new__(tsvg.__class__)
    converted_tsvg.__dict__.update(tsvg.__dict__)
    
    converted_sg = sg.__class__.__new__(sg.__class__)
    converted_sg.__dict__.update(sg.__dict__)
    
    projection_geometries = {}
    for i, pg in sg.projection_geometries.items():
        converted_volume, converted_projection = to_astra_compatible_operator_geometry(tsvg.volume_geometry, pg)
        projection_geometries[i] = converted_projection

    converted_tsvg.volume_geometry = converted_volume
    converted_sg.projection_geometries = projection_geometries
    return converted_tsvg, converted_sg
   
def make_link_view(link, view_array):
    """
    Create a temporary Link object from a view into an existing array/tensor.
    Ensures it is C_CONTIGUOUS (NumPy) or contiguous (Torch) for ASTRA.
    Returns: (view_link, fallback_copy, original_view, possibly_copied_view)
    """
    import numpy as np
    import torch

    fallback = False
    original_view = view_array

    if isinstance(view_array, np.ndarray):
        if not (view_array.flags["C_CONTIGUOUS"] and view_array.flags["ALIGNED"]):
            view_array = np.ascontiguousarray(view_array)
            fallback = True

    elif isinstance(view_array, torch.Tensor):
        if not view_array.is_contiguous():
            view_array = view_array.contiguous()
            fallback = True

    else:
        raise TypeError(f"Unsupported view_array type: {type(view_array)}")

    # Bypass constructor to preserve shared memory
    view_link = type(link).__new__(type(link))
    view_link.__dict__.update(link.__dict__)
    view_link._data = view_array
    view_link._shape = view_array.shape
    view_link._num_partition = 1

    return view_link, fallback, original_view, view_array

def reshape_if_flat(data, target_shape): # TODO: will go utils
    expected_size = np.prod(target_shape)
    actual_size = data.numel() if hasattr(data, "numel") else data.size

    if data.shape != target_shape:
        if actual_size == expected_size:
            return data.reshape(target_shape)
        else:
            raise ValueError(f"Cannot reshape input of shape {data.shape} (size {actual_size}) "
                             f"to expected shape {target_shape} (size {expected_size})")
    return data

def dynamicoperator(time_stacked_volume_geometry, 
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1):
    """
    Create dynamic tomographic operator as a block of tomographic operators.
    """
    return DynamicOperator(time_stacked_volume_geometry=time_stacked_volume_geometry, scan_geometry=scan_geometry, voxel_supersampling=voxel_supersampling, detector_supersampling=detector_supersampling)

def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)
    
class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.
    """
    def __init__(self, time_stacked_volume_geometry, scan_geometry, voxel_supersampling=1, detector_supersampling=1):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry

        tsvg, sg = to_astra_compatible_dynamic_operator_geometry(
            time_stacked_volume_geometry, scan_geometry
        )
        self.astra_compat_tsvg = tsvg
        self.astra_compat_sg = sg
        
        self.voxel_supersampling=voxel_supersampling
        self.detector_supersampling=detector_supersampling
      
        self.astra_projectors = self._create_astra_projectors()
        
        #self.shape = self._get_operator_shape() 
        self._transpose = DynamicBackprojectionOperator(self)

    def _create_astra_projectors(self):
        astra_projectors = {}
       
        for i, pg in self.astra_compat_sg.projection_geometries.items():
            astra_projectors[i] = create_astra_projector(
                self.astra_compat_tsvg.volume_geometry, pg,
                voxel_supersampling=self.voxel_supersampling,
                detector_supersampling=self.detector_supersampling,
            )
        return astra_projectors

    '''
    def _get_operator_shape(self):
        """Calculate the operator shape (volume to sinogram dimensions)."""
        num_voxels = np.prod(self.time_stacked_volume_geometry.shape) 
        num_projections = sum(
            (np.prod(pg.det_shape) * pg.num_angles) for pg in self.scan_geometry.projection_geometries.values()
        )
        return (num_projections, num_voxels)
    '''
    def _fp(self, volume, out=None):
        volume_shape = self.domain_shape
        volume = reshape_if_flat(volume, volume_shape)
        num_partition = self.astra_compat_tsvg.num_bins
        tsvlink = _to_link(self.astra_compat_tsvg, volume)

        if out is not None:
             slink = _to_link(self.astra_compat_sg, out)
        
        if out is not None:
            slink = _to_link(self.astra_compat_sg, out)
        else:
             slink = tsvlink.new_empty(self.range_shape, num_partition)
        
        for i in range(num_partition):
             input_data = tsvlink.data[..., i]
             input_link, _, _, _ = make_link_view(tsvlink, input_data)
 
             output_data = slink.data[..., i]
             output_link, fallback, orig_view, new_view = make_link_view(slink, output_data)
 
             direct_fp(self.astra_projectors[i], input_link, output_link, additive=False) # Temporarily additive=False
             if fallback:
                 orig_view[:] = new_view
 
             # sanity check:
             #for j in range(num_partition):
             #    print(f"Output after frame {i}:", slink.data[..., j].mean())
 
        if isinstance(volume, Data):
            return ts.data(self.scan_geometry, slink.data) # This wont work as Data class does not support scan_geometry!
        else:
            return slink.data

    def _bp(self, projection, out=None):
        projection_shape = self.range_shape
        projection = reshape_if_flat(projection, projection_shape)         
        num_partition = self.astra_compat_tsvg.num_bins
        slink = _to_link(self.astra_compat_sg, projection)
 
        if out is not None:
            tsvlink = _to_link(self.astra_compat_vg, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, num_partition)
 
        for i in range(num_partition):
            input_data = slink.data[..., i]
            input_link, _, _, _ = make_link_view(slink, input_data)
 
            output_data = tsvlink.data[..., i]
            output_link, fallback, orig_view, new_view = make_link_view(tsvlink, output_data)
 
            direct_bp(self.astra_projectors[i], output_link, input_link, additive=False)
 
            if fallback:
                orig_view[...] = new_view
 
             # debug:
             # print(f"[BP frame {i}] mean =", tsvlink.data[..., i].mean())
 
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
            return ts.operator(self.time_stacked_volume_geometry[index], self.scan_geometry[index])
        elif isinstance(index, slice):
            return DynamicOperator(self.time_stacked_volume_geometry[index], self.scan_geometry[index])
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
        #return (*ts.links.geometry_shape(self.astra_compat_tsvg.volume_geometry), self.scan_geometry.num_bins)
        return tsd.links.geometry_shape(self.astra_compat_tsvg)

    @property
    def range_shape(self):
        #return (*ts.links.geometry_shape(self.astra_compat_sg.projection_geometries[0]), self.scan_geometry.num_bins) 
        return tsd.links.geometry_shape(self.astra_compat_sg)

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