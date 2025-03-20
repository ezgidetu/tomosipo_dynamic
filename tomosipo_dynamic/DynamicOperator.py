import numpy as np
import tomosipo_dynamic as tsd
from tomosipo.Data import Data
from tomosipo.Operator import to_astra_compatible_operator_geometry
from tomosipo.astra import (
    create_astra_projector,
    direct_fp,
    direct_bp,
)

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
    for t in range(sg.num_subscan):
        converted_volume, converted_projection = to_astra_compatible_operator_geometry(tsvg.volume_geometry, sg.projection_geometries[t])
        projection_geometries[t] = converted_projection
    
    converted_tsvg.volume_geometry = converted_volume
    converted_sg.projection_geometries = projection_geometries
    
    return converted_tsvg, converted_sg
   

def dynamicoperator(time_stacked_volume_geometry, scan_geometry):
    """
    Create dynamic tomographic operator as a block of tomographic operators.
    """
    return DynamicOperator(time_stacked_volume_geometry=time_stacked_volume_geometry, scan_geometry=scan_geometry)

def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)
    
class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.
    """

    def __init__(self, time_stacked_volume_geometry, scan_geometry):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry

        tsvg, sg = to_astra_compatible_dynamic_operator_geometry(
            time_stacked_volume_geometry, scan_geometry
        )
        self.astra_compat_tsvg = tsvg
        self.astra_compat_sg = sg
      
        #self.astra_projectors = self._create_astra_projectors()
        self.shape = self._get_operator_shape() 
        self._transpose = DynamicBackprojectionOperator(self)

    def _get_operator_shape(self):
        """Calculate the operator shape (volume to sinogram dimensions)."""
        num_voxels = np.prod(self.time_stacked_volume_geometry.shape) 
        num_projections = sum(
            (np.prod(pg.det_shape) * pg.num_angles) for pg in self.scan_geometry.projection_geometries.values()
        )
        return (num_projections, num_voxels)

    def _fp(self, volume, out=None):
        tsvlink = _to_link(self.astra_compat_tsvg, volume)     

        if out is not None:
            slink = _to_link(self.astra_compat_sg, out)
        else:        
            slink = tsvlink.new_empty(self.range_shape)   
                 
        direct_fp(self.astra_projector, tsvlink, slink, additive=False) # Temporarily additive=False
        
    def __call__(self, volume):
        return self._fp(volume)

    def transpose(self):
        return self._transpose

    def __getitem__(self, index):
        if isinstance(index, int):
            return DynamicOperator(self.time_stacked_volume_geometry[index], self.scan_geometry[index])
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
        #return (*ts.links.geometry_shape(self.astra_compat_tsvg.volume_geometry), self.scan_geometry.num_subscan)
        return tsd.links.geometry_shape(self.astra_compat_tsvg)

    @property
    def range_shape(self):
        #return (*ts.links.geometry_shape(self.astra_compat_sg.projection_geometries[0]), self.scan_geometry.num_subscan) 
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