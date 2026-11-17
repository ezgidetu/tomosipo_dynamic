import tomosipo
from typing import Union
from tomosipo.geometry.volume_vec import VolumeVectorGeometry
from tomosipo.geometry.volume import VolumeGeometry, Extent, ToShape3D, ToPos, ToSize3D

def is_timestackedvolume(g):
    return isinstance(g, TimeStackedVolumeGeometry)

def time_stacked_volume(
    *,
    num_bins: int,
    shape: ToShape3D = (1, 1, 1),
    pos: ToPos = None,
    size: ToSize3D = None,
    extent: Extent = None,
) -> "TimeStackedVolumeGeometry":
    """
    Create a TimeStackedVolumeGeometry.

    Parameters
    ----------
    num_bins : int
        The number of bins in the dynamic sequence.
    shape, pos, size, extent :
        Passed to tomosipo.volume to build the volume geometry shared by every bin.

    Returns
    -------
    TimeStackedVolumeGeometry
    """

    volume_geometry = tomosipo.volume(shape=shape, pos=pos, size=size, extent=extent)
    return TimeStackedVolumeGeometry(volume_geometry, num_bins)

class TimeStackedVolumeGeometry:
    """
    A dynamic volume geometry where every bin shares the same volume geometry.

    Parameters
    ----------
    volume_geometry : Union[VolumeGeometry, VolumeVectorGeometry]
        The volume geometry shared by every bin.
    num_bins : int
        The number of bins in the dynamic sequence.
    """
    
    def __init__(self, volume_geometry: Union[VolumeGeometry, VolumeVectorGeometry], num_bins: int):
        self.volume_geometry = volume_geometry
        self.num_bins = num_bins        
    
    def __repr__(self):
        return f"TimeStackedVolumeGeometry(volume_geometry={self._volume_geometry}, num_bins={self._num_bins})"

    def __eq__(self, other):
        if not isinstance(other, TimeStackedVolumeGeometry):
            return NotImplemented
        return self._num_bins == other._num_bins and self._volume_geometry == other._volume_geometry
        
    def __getitem__(self, index: Union[int, slice]):        
        """
        Return the volume geometry of one bin, or a TimeStackedVolumeGeometry over a range of bins.

        Parameters
        ----------
        index : int or slice
            A bin index in [0, num_bins - 1], or a slice with step 1.

        Returns
        -------
        Union[VolumeGeometry, VolumeVectorGeometry, TimeStackedVolumeGeometry]
            The shared volume geometry for an int, a TimeStackedVolumeGeometry for a slice.
        """
        if isinstance(index, int):
            if not 0 <= index < self._num_bins:
                raise IndexError("Bin index out of range")
            return self._volume_geometry

        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            return TimeStackedVolumeGeometry(self._volume_geometry, stop - start)

        raise TypeError("Index must be an integer or a slice.")

    
    def rebin(self, num_bins: int):
        """
        Change the number of bins in place.

        The volume geometry is shared by every bin, so rebinning only
        updates the bin count. Counterpart of ScanGeometry.rebin.
        """
        self.num_bins = num_bins

    def to_vec(self):
        """Return the same time stacking over the vector form of the volume geometry."""
        return TimeStackedVolumeGeometry(self._volume_geometry.to_vec(), self._num_bins)

    @property
    def volume_geometry(self):
        return self._volume_geometry
    
    @volume_geometry.setter
    def volume_geometry(self, value: Union[VolumeGeometry, VolumeVectorGeometry]):
        if not isinstance(value, (VolumeGeometry, VolumeVectorGeometry)):
            raise TypeError("volume_geometry must be an instance of VolumeGeometry or VolumeVectorGeometry")
        self._volume_geometry = value

    @property
    def num_bins(self):
        return self._num_bins
        
    @num_bins.setter
    def num_bins(self, value):
        if not isinstance(value, int) or value <= 0:
            raise ValueError("num_bins must be a positive integer")
        self._num_bins = value
