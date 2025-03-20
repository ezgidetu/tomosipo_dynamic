from tomosipo.geometry.volume_vec import VolumeVectorGeometry
from tomosipo.geometry.volume import VolumeGeometry
from typing import Union

def is_timestackedvolume(g):
    return isinstance(g, TimeStackedVolumeGeometry)

def time_stacked_volume(
    volume_geometry: VolumeVectorGeometry, num_subscans: int
) -> "TimeStackedVolumeGeometry":
    """
    Function to create a TimeStackedVolumeGeometry instance.

    Parameters
    ----------
    volume_geometry : VolumeVectorGeometry
        The base volume geometry that remains constant across frames.
    num_subscans : int
        The number of subscans or frames in the dynamic sequence.

    Returns
    -------
    TimeStackedVolumeGeometry
        An instance of TimeStackedVolumeGeometry.
    """
    return TimeStackedVolumeGeometry(volume_geometry, num_subscans)

class TimeStackedVolumeGeometry:
    """
    Represents a dynamic volume geometry where each frame shares the same volume geometry.

    Parameters
    ----------
    volume_geometry : Union[VolumeGeometry, VolumeVectorGeometry]
        The base volume geometry that remains constant across frames.
    num_subscans : int
        The number of subscans or frames in the dynamic sequence.
    """
    
    def __init__(self, volume_geometry: Union[VolumeGeometry, VolumeVectorGeometry], num_subscans: int):
        if not isinstance(volume_geometry, (VolumeGeometry, VolumeVectorGeometry)):
            raise TypeError("volume_geometry must be an instance of VolumeGeometry or VolumeVectorGeometry")
        if not isinstance(num_subscans, int) or num_subscans <= 0:
            raise ValueError("num_subscans must be a positive integer")
        
        self._volume_geometry = volume_geometry
        self._num_subscans = num_subscans
    
    def __repr__(self):
        return f"TimeStackedVolumeGeometry(volume_geometry={self._volume_geometry}, num_subscans={self._num_subscans})"
    
    def __getitem__(self, index: Union[int, slice]):
        """
        Get the volume geometry for a specific frame index or slice it by time frames.
        
        Parameters
        ----------
        index : int or slice
            The frame index (must be within range [0, num_subscans - 1]) or a slice object.
        
        Returns
        -------
        Union[VolumeGeometry, VolumeVectorGeometry, TimeStackedVolumeGeometry]
            The volume geometry for the specified frame or a new TimeStackedVolumeGeometry instance for the sliced frames.
        """
        if isinstance(index, int):
            if not (0 <= index < self._num_subscans):
                raise IndexError("Frame index out of range")
            return self._volume_geometry
        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_subscans)
            num_sliced_subscans = len(range(start, stop, step))
            return TimeStackedVolumeGeometry(self._volume_geometry, num_sliced_subscans)
        else:
            raise TypeError("Index must be an integer or a slice")
    
    def to_vec(self):
        """
        Converts the repeated volume geometry to a list of repeated volume vector geometries.
        
        Returns
        -------
        list of VolumeVectorGeometry
            A list of volume vector geometries, one for each frame.
        """
        return self._volume_geometry.to_vec * self._num_subscans
    
    @property
    def shape(self):
        return (*self._volume_geometry.shape, self._num_subscans)
    
    @property
    def num_subscans(self):
        return self._num_subscans
    
    @property
    def volume_geometry(self):
        return self._volume_geometry
    
    @volume_geometry.setter
    def volume_geometry(self, value: Union[VolumeGeometry, VolumeVectorGeometry]):
        if not isinstance(value, (VolumeGeometry, VolumeVectorGeometry)):
            raise TypeError("volume_geometry must be an instance of VolumeGeometry or VolumeVectorGeometry")
        self._volume_geometry = value
    
