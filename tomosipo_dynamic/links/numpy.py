import numpy as np
import warnings
from contextlib import contextmanager
from .dynamic_base import DynamicLink, backends


class NumpyLink(DynamicLink):
    """DynamicLink implementation for numpy arrays"""

    def __init__(self, shape, initial_value, num_partition):
        super(NumpyLink, self).__init__(shape, initial_value, num_partition)

        # Skip processing if it is a view of an existing NumpyLink
        #if getattr(self, "_view_mode", False):
        #    self._data = initial_value  
        #    return
    
        if initial_value is None:
            self._data = np.zeros(shape, dtype=np.float32)
        elif np.isscalar(initial_value):
            self._data = np.zeros(shape, dtype=np.float32)
            self._data[:] = initial_value
        else:
            initial_value = np.array(initial_value, copy=False)
            if initial_value.shape != shape:
                raise ValueError(
                    "Cannot link array. "
                    f"Expected array of shape {shape}. Got {initial_value.shape}"
                )
            # Make contiguous:
            if initial_value.dtype != np.float32:
                warnings.warn(
                    f"The parameter initial_value is of type {initial_value.dtype}; expected `np.float32`. "
                    f"The type has been Automatically converted. "
                    f"Use `ts.link(x.astype(np.float32))' to inhibit this warning. "
                )
                initial_value = initial_value.astype(np.float32)
            if not (
                initial_value.flags["C_CONTIGUOUS"] and initial_value.flags["ALIGNED"]
            ):
                warnings.warn(
                    f"The parameter initial_value should be C_CONTIGUOUS and ALIGNED. "
                    f"It has been automatically made contiguous and aligned. "
                    f"Use `ts.link(np.ascontiguousarray(x))' to inhibit this warning. "
                )
                initial_value = np.ascontiguousarray(initial_value)

            self._data = initial_value


    ###########################################################################
    #                      "Protocol" functions / methods                     #
    ###########################################################################
    @staticmethod
    def __accepts__(initial_value):
        # `NumpyLink' is the default backend, so it should accept
        # an initial_value of `None'.
        if initial_value is None:
            return True
        elif isinstance(initial_value, np.ndarray):
            return True
        elif np.isscalar(initial_value):
            return True
        else:
            return False

    def __compatible_with__(self, other):
        if isinstance(other, NumpyLink):
            return True
        else:
            return NotImplemented

    ###########################################################################
    #                                Properties                               #
    ###########################################################################
    
    @property
    def linked_data(self):
        """Returns a numpy array or GPULink object

        :returns:
        :rtype:

        """
        return self._data
    
    '''
    # compatible with geometry but not efficient
    @property
    def linked_data(self):
        offset = getattr(self, "_partition_offset", 0)
        data = self._data[..., offset]  # (1, H, W) — removes partition dim
        
        # Optional: if ASTRA expects 4D (1, H, W, 1), add singleton back
        if self._num_partition == 1 and self._shape != data.shape:
            data = np.expand_dims(data, axis=-1)

        if not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)

        return data
    '''
    '''
    @property
    def linked_data(self):
        offset = getattr(self, "_partition_offset", 0)
        data = self._data[..., offset : offset + 1]  # shape: (1, H, W, 1)
        
        if not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)
        return data
    ''' 
    @property
    def data(self):
        """Returns a shared numpy array with the underlying data.

        Changes to the return value will be reflected in the astra
        data.

        If you want to avoid this, consider copying the data
        immediately, using `np.copy` for instance.

        NOTE: if the underlying object is an Astra projection data
        type, the order of the axes will be in (Y, num_angles, X)
        order.

        :returns: np.array
        :rtype: np.array

        """
        return self._data

    @data.setter
    def data(self, val):
        raise AttributeError(
            "You cannot change which array backs a dataset.\n"
            "To change the underlying data instead, use: \n"
            " >>> x.data[:] = new_data\n"
        )

    ###########################################################################
    #                             Context manager                             #
    ###########################################################################
    @contextmanager
    def context(self):
        """Context-manager to manage ASTRA interactions

        This is a no-op for numpy data.

        """
        yield

    ###########################################################################
    #                            New data creation                            #
    ###########################################################################
    def new_zeros(self, shape, num_partition):
        return NumpyLink(
            shape,
            np.zeros(shape, dtype=self._data.dtype),
            num_partition
        )

    def new_full(self, shape, value, num_partition):
        return NumpyLink(
            shape,
            np.full(shape, value, dtype=self._data.dtype),
            num_partition
        )

    def new_empty(self, shape, num_partition):
        return NumpyLink(
            shape,
            np.empty(shape, dtype=self._data.dtype),
            num_partition
        )

    def clone(self):
        return NumpyLink(self._data.shape, np.copy(self._data), self._num_partition)

backends.append(NumpyLink)
