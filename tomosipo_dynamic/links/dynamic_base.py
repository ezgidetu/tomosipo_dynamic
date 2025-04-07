from contextlib import contextmanager
import warnings
import tomosipo_dynamic as tsd
from tomosipo.links.base import Link   #, backends

### NOT READY TO USE! 

backends = [
    # numpy backend is imported by default;
    # torch backend is only supported when the PyTorch package has been installed;
    # cupy backend is only supported when the CuPy package has been installed.
]

def dynamic_link(geometry, arr):
    shape = geometry_shape(geometry)
    num_partition = geometry.num_bins
    
    for backend in backends:
        if backend.__accepts__(arr):
            return backend(shape, arr, num_partition)
    raise ValueError(f"An initial_value of class {type(arr)} is not supported for dynamic linking. ")

def geometry_shape(geometry):
    g = geometry

    if tsd.geometry.is_timestackedvolume(g):
        return g.shape
    elif tsd.geometry.is_scan(g):
        pg = next(iter(g.projection_geometries.values()))
        return (pg.det_shape[0], pg.num_angles, pg.det_shape[1], g.num_bins)     
    else:
        raise ValueError(
            f"Geometry '{type(geometry)}' is not supported. Cannot determine if time_stacked_volume or scan geometry."
        )

def are_compatible(link_a, link_b):
    a_compat_with_b = link_a.__compatible_with__(link_b)
    if a_compat_with_b is True:
        return True
    elif a_compat_with_b == NotImplemented:
        b_compat_with_a = link_b.__compatible_with__(link_a)
        if b_compat_with_a is True:
            return True
        elif b_compat_with_a == NotImplemented:
            warnings.warn(
                f"Cannot determine if link of type {type(link_a)} is compatible with {type(link_b)}. "
                "Continuing anyway."
            )
        else:
            return False
    else:
        return False
    
class DynamicLink(Link):
    """Base class for dynamic (time-dependent) link types"""

    def __init__(self, shape, initial_value, num_partition):
        self._num_partition = num_partition  
        super().__init__(shape, initial_value)

    ###########################################################################
    #                      "Protocol" functions / methods                     #
    ###########################################################################
    @staticmethod
    def __accepts__(initial_value):
        """Determines if the link class can handle the given initial value"""
        raise NotImplementedError()

    def __compatible_with__(self, other):
        """Can ASTRA project from this link to other link?"""
        raise NotImplementedError()

    ###########################################################################
    #                                Properties                               #
    ###########################################################################
    @property
    def linked_data(self):
        """Returns the linked data"""
        raise NotImplementedError()

    @property
    def data(self):
        """Returns the underlying data"""
        raise NotImplementedError()

    @data.setter
    def data(self, val):
        raise AttributeError(
            "You cannot change which array backs a dataset.\n"
            "To change the underlying data instead, use: \n"
            " >>> x.data[:] = new_data\n"
        )

    @property
    def shape(self):
        return self._shape

    @property
    def num_partition(self):
        return self._num_partition
    
    ###########################################################################
    #                            Indexing support                             #
    ###########################################################################
    '''
    def __getitem__(self, index):
        if not (0 <= index < self._num_partition):
            raise IndexError("Index out of range")

        return self._create_partition_view(index)

    def _create_partition_view(self, index: int):
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new._partition_offset = index
        new._num_partition = 1
        new._shape = self.shape[:-1]  
        new._view_mode = True         
        return new
    '''
    ###########################################################################
    #                             Context manager                             #
    ###########################################################################
    @contextmanager
    def context(self):
        """Context-manager to manage ASTRA interactions"""
        raise NotImplementedError()

    ###########################################################################
    #                            New data creation                            #
    ###########################################################################
    def new_zeros(self, shape, num_partition):
        raise NotImplementedError()

    def new_full(self, shape, value, num_partition):
        raise NotImplementedError()

    def new_empty(self, shape, num_partition):
        raise NotImplementedError()

    def clone(self):
        raise NotImplementedError()

