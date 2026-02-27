from contextlib import contextmanager
import tomosipo_dynamic as tsd
from tomosipo.links.base import Link


backends = [
    # numpy backend is imported by default;
    # torch backend is only supported when the PyTorch package has been installed;
    # cupy backend is only supported when the CuPy package has been installed.
]

def dynamic_link(geometry, arr):
    shape = geometry_shape(geometry)

    for backend in backends:
        if backend.__accepts__(arr):
            return backend(shape, arr, geometry.num_bins)
    raise ValueError(f"An initial_value of class {type(arr)} is not supported for dynamic linking. ")

def geometry_shape(geometry):
    g = geometry

    if tsd.geometry.is_timestackedvolume(g):
        return (g.num_bins,) + g.volume_geometry.shape
    elif tsd.geometry.is_scan(g):
        pg = next(iter(g.projection_geometries.values()))
        return (g.num_bins, g.det_shape[0], pg.shape[0], g.det_shape[1])
    else:
        raise ValueError(
            f"Geometry '{type(geometry)}' is not supported. Cannot determine if time_stacked_volume or scan geometry."
        )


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
    #                             Context manager                             #
    ###########################################################################
    @contextmanager
    def context(self):
        """Context-manager to manage ASTRA interactions"""
        raise NotImplementedError()

    ###########################################################################
    #                            New data creation                            #
    ###########################################################################
    def new_empty(self, shape, num_partition):
        raise NotImplementedError()

