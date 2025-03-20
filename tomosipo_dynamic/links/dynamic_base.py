from contextlib import contextmanager
import warnings
import tomosipo_dynamic as tsd
from tomosipo.links.base import Link, backends

### NOT READY TO USE! 

def dynamic_link(geometry, arr, num_frames=1):
    shape = geometry_shape(geometry)

    for backend in backends:
        if backend.__accepts__(arr):
            return backend(shape, arr, num_frames)
    raise ValueError(f"An initial_value of class {type(arr)} is not supported for dynamic linking. ")

def geometry_shape(geometry):
    g = geometry

    if tsd.geometry.is_timestackedvolume(g):
        return g.shape
    elif tsd.geometry.is_scan(g):
        return (g[0].det_shape[0], g[0].num_angles, g[0].det_shape[1], g.num_subscan)     
    else:
        raise ValueError(
            f"Geometry '{type(geometry)}' is not supported. Cannot determine if volume or projection geometry."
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

    def __init__(self, shape, initial_value, num_frames):
        self._num_frames = num_frames  # Number of time frames
        shape = (num_frames,) + shape  # Add time dimension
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
        """Returns the linked multi-frame data"""
        raise NotImplementedError()

    @property
    def data(self):
        """Returns the underlying dynamic data"""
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
    def num_frames(self):
        return self._num_frames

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
    def new_zeros(self, shape):
        raise NotImplementedError()

    def new_full(self, shape, value):
        raise NotImplementedError()

    def new_empty(self, shape):
        raise NotImplementedError()

    def clone(self):
        raise NotImplementedError()

