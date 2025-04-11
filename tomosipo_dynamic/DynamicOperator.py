import astra
import numpy as np
import tomosipo_dynamic as tsd
import tomosipo as ts   # just for ts.data! Will be removed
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
    
    projection_geometries = []
    for k in range(tsvg.num_bins):
        converted_volume, converted_projection = to_astra_compatible_operator_geometry(tsvg[k], sg[k])
        projection_geometries.append(astra.geom_2vec(converted_projection.to_astra())['Vectors']) # vector değil ki!
    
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

def reshape_if_flat(volume, target_shape): # will go utils
    expected_size = np.prod(target_shape)
    actual_size = volume.numel() if hasattr(volume, "numel") else volume.size

    if volume.shape != target_shape:
        if actual_size == expected_size:
            return volume.reshape(target_shape)
        else:
            raise ValueError(f"Cannot reshape input of shape {volume.shape} (size {actual_size}) "
                             f"to expected shape {target_shape} (size {expected_size})")
    return volume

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
        
        self.shape = self._get_operator_shape() 
        self._transpose = DynamicBackprojectionOperator(self)

    def _create_astra_projectors(self):
        astra_projectors = []
       
        for i in self.astra_compat_sg.projection_geometries:
            astra_projectors.append(create_astra_projector(
                self.astra_compat_tsvg.volume_geometry,
                self.astra_compat_sg.projection_geometries[i],
                voxel_supersampling=self.voxel_supersampling,
                detector_supersampling=self.detector_supersampling,
            ))
        return astra_projectors

    def _get_operator_shape(self):
        """Calculate the operator shape (volume to sinogram dimensions)."""
        num_voxels = np.prod(self.time_stacked_volume_geometry.shape) 
        num_projections = sum(
            (np.prod(pg.det_shape) * pg.num_angles) for pg in self.scan_geometry.projection_geometries.values()
        )
        return (num_projections, num_voxels)

    def _fp(self, volume, out=None):
        volume_shape = self.domain_shape
        volume = reshape_if_flat(volume, volume_shape)
        num_tsvg_partition = self.astra_compat_tsvg.num_bins
        num_sg_partition = self.astra_compat_sg.num_bins
        tsvlink = _to_link(self.astra_compat_tsvg, volume)

        if out is not None:
            slink = _to_link(self.astra_compat_sg, out)
        else:
            slink = tsvlink.new_empty(self.range_shape, num_sg_partition)
        
        for i in range(num_tsvg_partition):
            input_data = tsvlink.data[..., i]
            input_link, _, _, _ = make_link_view(tsvlink, input_data)
            for j in range(num_sg_partition):
                output_data = slink.data[..., j]
                output_link, fallback, orig_view, new_view = make_link_view(slink, output_data)

                direct_fp(self.astra_projectors[j], input_link, output_link, additive=False) 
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
        num_tsvg_partition = self.astra_compat_tsvg.num_bins
        num_sg_partition = self.astra_compat_sg.num_bins
        slink = _to_link(self.astra_compat_sg, projection)

        if out is not None:
            tsvlink = _to_link(self.astra_compat_vg, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, num_tsvg_partition)

        for i in range(num_sg_partition):
            input_data = slink.data[..., i]
            input_link, _, _, _ = make_link_view(slink, input_data)
            for j in range(num_tsvg_partition):
                output_data = tsvlink.data[..., j]
                output_link, fallback, orig_view, new_view = make_link_view(tsvlink, output_data)

                direct_bp(self.astra_projectors[i], output_link, input_link, additive=False)

                if fallback:
                    orig_view[...] = new_view

        return tsvlink.data

    def __call__(self, volume):
        return self._fp(volume)

    def transpose(self):
        return self._transpose

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, int):
            return ts.Operator(self.time_stacked_volume_geometry[index], self.scan_geometry[index])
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


class DynamicBackprojectionOperator:
    """
    Adjoint operator (backprojection) for dynamic tomography.
    """

    def __init__(self, parent):
        super(DynamicBackprojectionOperator, self).__init__()
        self.parent = parent
        self.shape = (parent.shape[1], parent.shape[0])

    def __call__(self, projection):
        return self.parent._bp(projection)

    def transpose(self):
        return self.parent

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