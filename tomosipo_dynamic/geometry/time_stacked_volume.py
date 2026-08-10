import tomosipo 
from tomosipo.geometry.volume_vec import VolumeVectorGeometry
from tomosipo.geometry.volume import VolumeGeometry
from typing import Union, Tuple, Iterable, Collection
# TODO: use tomosipo.types

def is_timestackedvolume(g):
    return isinstance(g, TimeStackedVolumeGeometry)

Extent = Union[
    Tuple[float, float],
    Tuple[
        Tuple[float, float],
        Tuple[float, float],
        Tuple[float, float],
    ],
]

def time_stacked_volume(
    *,
    num_bins: int,
    shape: Union[int, Tuple[int, int, int], Iterable[int]] = (1, 1, 1),
    pos: Union[float, Collection[float]] = None,
    size: Union[float, Tuple[float, float, float], Iterable[float]] = None,
    extent: Extent = None,     
) -> "TimeStackedVolumeGeometry":
    """
    Function to create a TimeStackedVolumeGeometry instance.

    Parameters
    ----------
    shape, pos, size, extent : 
        The parameters needed to create the base volume geometry that remains constant across bins.
    num_bins : int
        The number of bins in the dynamic sequence.

    Returns
    -------
    TimeStackedVolumeGeometry
        An instance of TimeStackedVolumeGeometry.
    """

    volume_geometry = tomosipo.volume(shape=shape, pos=pos, size=size, extent=extent)
    return TimeStackedVolumeGeometry(volume_geometry, num_bins)

class TimeStackedVolumeGeometry:
    """
    Represents a dynamic volume geometry where each bin shares the same volume geometry.

    Parameters
    ----------
    volume_geometry : Union[VolumeGeometry, VolumeVectorGeometry]
        The base volume geometry that remains constant across bins.
    num_bins : int
        The number of bins in the dynamic sequence.
    """
    
    def __init__(self, volume_geometry: Union[VolumeGeometry, VolumeVectorGeometry], num_bins: int):
        if not isinstance(volume_geometry, (VolumeGeometry, VolumeVectorGeometry)):
            raise TypeError("volume_geometry must be an instance of VolumeGeometry or VolumeVectorGeometry")
        if not isinstance(num_bins, int) or num_bins <= 0:
            raise ValueError("num_bins must be a positive integer")
        
        self._volume_geometry = volume_geometry
        self._num_bins = num_bins
    
    def __repr__(self):
        return f"TimeStackedVolumeGeometry(volume_geometry={self._volume_geometry}, num_bins={self._num_bins})"
    
    def __getitem__(self, index: Union[int, slice]):
        """
        Retrieve volume geometry by bin index or a sliced time-stacked volume geometry by a range of bins.

        Parameters
        ----------
        index : int or slice
            The bin index (must be in [0, num_bins - 1]) or a slice object.

        Returns
        -------
        Union[VolumeGeometry, TimeStackedVolumeGeometry]
            - VolumeGeometry: if index is an int (single bin).
            - TimeStackedVolumeGeometry: if index is a slice (multiple bins).
        """
        if isinstance(index, int):
            if not (0 <= index < self._num_bins):
                raise IndexError("Bin index out of range")
            return self._volume_geometry  # Same volume for each bin

        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            return TimeStackedVolumeGeometry(self._volume_geometry, stop - start)

        raise TypeError("Index must be an integer or a slice.")

    
    def rebin(self, num_bins: int):
        """
        Change the number of bins in place.

        The base volume geometry is shared by every bin, so rebinning only
        updates the bin count. Counterpart of ``ScanGeometry.rebin``.

        Parameters
        ----------
        num_bins : int
            The new number of bins in the dynamic sequence.
        """
        self.num_bins = num_bins

    def to_vec(self):
        """
        Convert to a TimeStackedVolumeGeometry over the vector form of the base volume geometry.

        Returns
        -------
        TimeStackedVolumeGeometry
            The same time stacking, with the base geometry converted to a
            VolumeVectorGeometry (counterpart of ``tomosipo``'s ``to_vec``).
        """
        return TimeStackedVolumeGeometry(self._volume_geometry.to_vec(), self._num_bins)

    @property
    def num_bins(self):
        return self._num_bins
    
    @property
    def volume_geometry(self):
        return self._volume_geometry
    
    @volume_geometry.setter
    def volume_geometry(self, value: Union[VolumeGeometry, VolumeVectorGeometry]):
        if not isinstance(value, (VolumeGeometry, VolumeVectorGeometry)):
            raise TypeError("volume_geometry must be an instance of VolumeGeometry or VolumeVectorGeometry")
        self._volume_geometry = value
    
    @num_bins.setter
    def num_bins(self, value):
        if not isinstance(value, int) or value <= 0:
            raise ValueError("num_bins must be a positive integer")
        self._num_bins = value
