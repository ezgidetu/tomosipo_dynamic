import tomosipo as ts
import numpy as np
from typing import Union

def is_scan(g):
    return isinstance(g, ScanGeometry)

def scan(
    *, num_sources=1, sources_angles=None, is_rotational=True, num_subscan=1, num_proj_per_subscan=None, projection_angles=None, subscan_rotation_offset=0, custom_angle_generator=None, geometry_type='parallel', geometry_params=None  
):
    """
    Create a scan geometry object.

    Parameters
    ----------
    num_sources : int, optional
        Number of sources in the scan. Default is 1.
    sources_angles : list or None, optional
        Angles for the sources. If None, angles are not set initially. Default is None.
    is_rotational : bool, optional
        Indicates whether the scan is rotational. Default is True.
    num_subscan : int, optional
        Number of subscans (time steps). Default is 1.
    num_proj_per_subscan : int or None, optional
        Number of projections per subscan. If None, projection_angles or custom_angle_generator must be provided. Default is None.
    projection_angles : list of lists or None, optional
        Explicit projection angles for each subscan. Default is None.
    subscan_rotation_offset : float, optional
        Offset applied to angles between subscans (in radians). Default is 0.
    custom_angle_generator : callable or None, optional
        A function to generate custom angles per subscan. Default is None.
    geometry_type : str, optional
        Type of geometry ('parallel' or 'cone'). Default is 'parallel'.
    geometry_params : dict or None, optional
        Additional parameters for the geometry. Default is None.

    Returns
    -------
    ScanGeometry
        The created scan geometry object.

    Raises
    ------
    ValueError
        If inputs conflict or are invalid.
    """
    if len(sources_angles) != num_sources:
        raise ValueError("Number of source angles must match num_sources.")
        
    if projection_angles and num_proj_per_subscan:
        raise ValueError("Specify either projection_angles or num_proj_per_subscan, not both.")
    
    if not is_rotational and num_proj_per_subscan != 1:
        raise ValueError("num_proj_per_subscan must be 1 when is_rotational is False.")
    
    return ScanGeometry(num_sources, sources_angles, is_rotational, num_subscan, num_proj_per_subscan, projection_angles, subscan_rotation_offset, custom_angle_generator, geometry_type, geometry_params)


class ScanGeometry(object):
    """A parametrized scan geometry managing a time series of projection geometries."""

    def __init__(self, num_sources=1, sources_angles=None, is_rotational=True, num_subscan=1, num_proj_per_subscan=None, projection_angles=None, subscan_rotation_offset=0, custom_angle_generator=None, geometry_type='parallel', geometry_params=None):
        """
        Create a scan geometry with support for multiple sources and subscans.

        Parameters
        ----------
        num_sources : int, optional
            Number of sources in the scan. Default is 1.
        sources_angles : list or None, optional
            Angles for the sources. If None, angles are not set initially. Default is None.
        is_rotational : bool, optional
            Indicates whether the scan is rotational. Default is True.
        num_subscan : int, optional
            Number of subscans (time steps). Default is 1.
        num_proj_per_subscan : int or None, optional
            Number of projections per subscan. If None, projection_angles or custom_angle_generator must be provided. Default is None.
        projection_angles : list of lists or None, optional
            Explicit projection angles for each subscan. Default is None.
        subscan_rotation_offset : float, optional
            Offset applied to angles between subscans (in degrees). Default is 0.
        custom_angle_generator : callable or None, optional
            A function to generate custom angles per subscan. Default is None.
        geometry_type : str, optional
            Type of geometry ('parallel' or 'cone'). Default is 'parallel'.
        geometry_params : dict or None, optional
            Additional parameters for the geometry. Default is None.
        """
        self._num_sources = num_sources
        self._sources_angles = sources_angles
        self._is_rotational = is_rotational
        self._num_subscan = num_subscan
        self._num_proj_per_subscan = num_proj_per_subscan         
        self._subscan_rotation_offset = subscan_rotation_offset
        self._custom_angle_generator = custom_angle_generator
        self._geometry_type = geometry_type
        self._geometry_params = geometry_params or {}
        self._projection_angles = self._generate_projection_angles(projection_angles)
        self._projection_geometries = self._generate_projection_geometries()        

    def _generate_projection_angles(self, projection_angles_list):
        """
        Generate projection angles for each subscan and source.

        Parameters
        ----------
        projection_angles_list : list of lists or None
            Explicit projection angles for each subscan. Default is None.

        Returns
        -------
        dict
            Dictionary of projection angles for each subscan and source.
        """
        projection_angles_dict = {}
        if projection_angles_list:
            # Use explicitly provided angles per source and subscan
            for time_frame in range(self._num_subscan):
                projection_angles_dict[time_frame] = {
                    source_id: projection_angles_list[source_id][time_frame] for source_id in range(self._num_sources)
                }
        elif self._num_proj_per_subscan:
            # Generate uniform angles with optional offset per subscan
            base_angles = np.linspace(0, 360, self._num_proj_per_subscan, endpoint=False)
            for time_frame in range(self._num_subscan):
                offset = time_frame * np.rad2deg(self._subscan_rotation_offset)
                projection_angles_dict[time_frame] = {
                    source_id: np.deg2rad((base_angles + offset + source_id * (360/self._num_sources)) % 360) for source_id in range(self._num_sources)
                }
        elif self._custom_angle_generator:
            # Generate angles using custom function per subscan and source
            for time_frame in range(self._num_subscan):
                projection_angles_dict[time_frame]  = {
                    source_id: self._custom_angle_generator(source_id, time_frame) for source_id in range(self._num_sources)
                }             
        else:
            raise ValueError("No method to generate projection angles. Provide num_proj_per_subscan, projection_angles, or custom_angle_generator.")

        return projection_angles_dict

    def _generate_projection_geometries(self):
        """
        Generate projection geometries for each subscan.

        Returns
        -------
        dict
            Dictionary of projection geometries for each subscan.
        """
        projection_geometries = {}
        for time_frame, angles_dict in self._projection_angles.items():
            all_angles = []
            for angles in angles_dict.values():
                all_angles.extend(angles)
            if self._geometry_type == 'parallel':
                projection_geometries[time_frame] = ts.parallel(
                    angles=np.array(all_angles).flatten(),
                    shape=self._geometry_params.get('shape', 1),
                    size=self._geometry_params.get('size', None)
                )
            elif self._geometry_type == 'cone':
                projection_geometries[time_frame] = ts.cone(
                    angles=np.array(all_angles).flatten(),
                    shape=self._geometry_params.get('shape', (1, 1)),
                    size=self._geometry_params.get('size', None),
                    cone_angle=self._geometry_params.get('cone_angle', None),
                    src_orig_dist=self._geometry_params.get('src_orig_dist', None),
                    src_det_dist=self._geometry_params.get('src_det_dist', None)
                )
            else:
                raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")
        return projection_geometries        

    def __repr__(self):
        """
        Create a string representation of the ScanGeometry object, showing the
        projection geometries for each source and time frame.

        Returns
        -------
        str
            String representation of the ScanGeometry object.
        """
        projections_repr = ",\n".join(
            f"    Time {time_frame}: {repr(geometry)}"
            for time_frame, geometry in sorted(self._projection_geometries.items())
        )
        return (
            f"ScanGeometry(num_sources={self._num_sources}, "
            f"sources_angles={self._sources_angles}, "
            f"is_rotational={self._is_rotational}, "
            f"num_subscan={self._num_subscan}, "
            f"num_proj_per_subscan={self._num_proj_per_subscan}, "
            f"subscan_rotation_offset={self._subscan_rotation_offset}, "
            f"geometry_type={self._geometry_type}, "
            f"geometry_params={self._geometry_params}, "
            f"projection_geometries={{\n{projections_repr}\n}})"
        )

    def __eq__(self, other):
        """
        Compare this ScanGeometry object with another for equality.

        Parameters
        ----------
        other : object
            The object to compare against.

        Returns
        -------
        bool
            True if the objects are equivalent, False otherwise.
        """
        if not isinstance(other, ScanGeometry):
            return False

        # Compare basic attributes
        if (
            self._num_sources != other._num_sources
            or self._sources_angles != other._sources_angles
            or self._is_rotational != other._is_rotational
            or self._num_subscan != other._num_subscan
            or self._num_proj_per_subscan != other._num_proj_per_subscan
            or self._subscan_rotation_offset != other._subscan_rotation_offset
            or self._geometry_type != other._geometry_type
            or self._geometry_params != other._geometry_params
        ):
            return False

        # Compare projection geometries
        if self._projection_geometries != other._projection_geometries:
            return False

        return True
    
    def __getitem__(self, index: Union[int, slice]):
        """
        Get the projection geometry for a specific frame index or a slice of frames.

        Parameters
        ----------
        index : int or slice
            If an integer, returns the projection geometry for that frame.
            If a slice, returns a new ScanGeometry instance with the sliced frames.

        Returns
        -------
        Union[ProjectionGeometry, ScanGeometry]
            The projection geometry for the specified frame or a new ScanGeometry instance.
        """
        if isinstance(index, int):
            if not (0 <= index < self._num_subscan):
                raise IndexError("Frame index out of range")
            return self._projection_geometries[index]

        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_subscan)
            num_sliced_subscan = len(range(start, stop, step))

            sliced_scan = self.__class__.__new__(self.__class__)  
            sliced_scan.__dict__.update(self.__dict__)  
            
            sliced_scan._num_subscan = num_sliced_subscan
            sliced_scan._projection_angles = {
                i: self._projection_angles[i] for i in range(start, stop, step)
            }
            sliced_scan._projection_geometries = {
                i: self._projection_geometries[i] for i in range(start, stop, step)
            }

            return sliced_scan

        else:
            raise TypeError("Index must be an integer or a slice")

            
     # Getters for private members
    @property
    def num_sources(self):
        return self._num_sources

    @property
    def sources_angles(self):
        return self._sources_angles.copy()

    @property
    def is_rotational(self):
        return self._is_rotational

    @property
    def num_subscan(self):
        return self._num_subscan

    @property
    def num_proj_per_subscan(self):
        return self._num_proj_per_subscan

    @property
    def subscan_rotation_offset(self):
        return self._subscan_rotation_offset

    @property
    def custom_angle_generator(self):
        return self._custom_angle_generator

    @property
    def geometry_type(self):
        return self._geometry_type

    @property
    def geometry_params(self):
        return self._geometry_params.copy()

    @property
    def projection_angles(self):
        return self._projection_angles.copy()

    @property
    def projection_geometries(self):
        return self._projection_geometries.copy()
    
    @projection_geometries.setter
    def projection_geometries(self, value):
        if not isinstance(value, dict):
            raise TypeError("projection_geometries must be a dictionary of projection geometries.")
        self._projection_geometries = value

