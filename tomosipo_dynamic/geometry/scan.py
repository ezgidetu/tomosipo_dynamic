import astra
import tomosipo as ts
import numpy as np
import warnings
from typing import Union, Callable, Optional, Dict, List

def is_scan(g):
    return isinstance(g, ScanGeometry)

def scan(
    *,
    sources_angles: Union[float, List[float]] = 0.0,
    is_rotational: bool = True,
    num_time_intervals: int = 180,
    angular_increment: Optional[float] = None,
    custom_angle_generator: Optional[Callable] = None,
    pg_type: str = 'parallel',
    pg_params: Optional[Dict] = None
):
    """
    Create a scan geometry object.

    Parameters
    ----------
    sources_angles : float or list of float, optional
        Angle(s) for the sources in radians. A single float or a list matching `num_sources`. 
        Default is 0.0.

    is_rotational : bool, optional
        Indicates whether the scan is rotational. Default is True.

    num_time_intervals : int, optional
        Number of time intervals. Default is 360.

    angular_increment : float or None, optional
        Angular step between projections in radians. Ignored if a custom_angle_generator is provided. 
        If not set, defaults to pi/180 (approximately 1 degree). Default is None.

    custom_angle_generator : callable or None, optional
        A function to generate custom projection angles. If provided, it overrides 
        angular_increment. Default is None.

    pg_type : str, optional
        Type of tomosipo projection geometry ('parallel' or 'cone'). Default is 'parallel'.

    pg_params : dict or None, optional
        Additional parameters for the tomosipo projection geometry (e.g., 'shape', 'size', 'cone_angle').
        Default is None.

    Returns
    -------
    ScanGeometry
        The created scan geometry object.

    Raises
    ------
    ValueError
        If inputs conflict or are invalid.
    TypeError
        If input types are incompatible.
    """
    if not (
            isinstance(sources_angles, (int, float)) or
            (isinstance(sources_angles, list) and all(isinstance(item, (int, float)) for item in sources_angles))
        ):
            raise TypeError("sources_angles must be a float or a list of floats.")

    if isinstance(sources_angles, (int, float)):
        sources_angles = [sources_angles]

    if angular_increment is not None and custom_angle_generator is not None:
        raise ValueError("Specify either angular_increment or custom_angle_generator, not both.")

    if custom_angle_generator is None:
        if is_rotational:
            if angular_increment is None:
                angular_increment = np.pi / 180
        else:
            if angular_increment is not None and angular_increment != 0:
                warnings.warn("angular_increment is set manually but is_rotational is False. Overriding it to 0.")
            angular_increment = 0.0

    return ScanGeometry(
        sources_angles=sources_angles,
        is_rotational=is_rotational,
        num_time_intervals=num_time_intervals,
        angular_increment=angular_increment,
        custom_angle_generator=custom_angle_generator,
        pg_type=pg_type,
        pg_params=pg_params
    )


class ScanGeometry(object):
    """A parametrized scan geometry managing a time series of projection geometries."""

    def __init__(
        self,
        sources_angles=0.0,
        is_rotational=True,
        num_time_intervals=180,
        angular_increment=None,
        custom_angle_generator=None,
        pg_type='parallel',
        pg_params=None
    ):
        """
        Create a scan geometry with support for multiple sources and time intervals.

        Parameters
        ----------
        sources_angles : float or list of float, optional
            Angles for the sources in radians. Can be a single float or a list matching num_sources.
            Default is 0.0.

        is_rotational : bool, optional
            Indicates whether the scan is rotational. Default is True.

        num_time_intervals : int, optional
            Number of time intervals (i.e. projection steps). Default is 360.

        angular_increment : float or None, optional
            Angular step between projections in radians. Ignored if a custom_angle_generator is provided.
            If None, defaults to pi/180. Default is None.

        custom_angle_generator : callable or None, optional
            A function that returns the projection angles per time step. Overrides angular_increment
            if provided. Default is None.

        pg_type : str, optional
            Projection geometry type ('parallel', 'cone'). Default is 'parallel'.

        pg_params : dict or None, optional
            Parameters for the tomosipo projection geometry. Default is None.
        """        
        self._sources_angles = sources_angles
        self._num_sources = len(sources_angles)
        self._is_rotational = is_rotational
        self._num_time_intervals = num_time_intervals
        self._angular_increment = angular_increment
        self._custom_angle_generator = custom_angle_generator
        self._pg_type = pg_type
        self._pg_params = pg_params or {}

        # Default binning strategy: one bin corresponds to a full coverage of the angular range.
        self._bin_size = self._num_sources if self._angular_increment == 0 else int((np.pi // self._angular_increment) + (np.pi % self._angular_increment != 0))
        self._num_bins = (self._num_time_intervals + self._bin_size - 1) // self._bin_size # TODO: This assumes the sources are fired simultaneously! What about non-rotational systems?

        self._projection_angles = self._generate_projection_angles()
        self._projection_geometries = self._generate_projection_geometries()
       
    def _generate_projection_angles(self): 
        """
        Generate a dictionary mapping each time interval to a list of tuples:
        (projection angle in radians, source index).
        
        Example:
            {
                0: [(0.0, 0), (1.57, 1)],
                1: [(1.57, 0), (3.14, 1)],
                ...
            }
        """
        projection_angles = {}
        if self._custom_angle_generator is not None:
            all_source_angles = [
                self._custom_angle_generator(base_angle, self._num_time_intervals)
                for base_angle in self._sources_angles
            ]

            for t in range(self._num_time_intervals):
                angles_t = [
                    (all_source_angles[s_idx][t], s_idx)
                    for s_idx in range(self._num_sources)
                ]
                projection_angles[t] = angles_t

        else:
            angular_inc = self._angular_increment or (np.pi / 180)  

            for t in range(self._num_time_intervals):
                angles_t = [
                    (base_angle + t * angular_inc, s_idx)
                    for s_idx, base_angle in enumerate(self._sources_angles)
                ]
                projection_angles[t] = angles_t

        return projection_angles

    def _generate_projection_geometries(self):
        """
        Generate projection geometries for each time frame in a source-agnostic manner.

        Returns
        -------
        list
            List of Astra projection geometry dictionaries for each time interval.
        """
        projection_geometries = []

        for angle_list in self._projection_angles.values():
            merged_angles = [angle for angle, _ in angle_list]  # Ignore 'source' 

            if self._pg_type == 'parallel':
                geometry = ts.parallel(
                    angles=merged_angles,
                    shape=self._pg_params.get('shape', 1),
                    size=self._pg_params.get('size', None)
                )
            elif self._pg_type == 'cone':
                geometry = ts.cone(
                    angles=merged_angles,
                    shape=self._pg_params.get('shape', (1, 1)),
                    size=self._pg_params.get('size', None),
                    cone_angle=self._pg_params.get('cone_angle', None),
                    src_orig_dist=self._pg_params.get('src_orig_dist', None),
                    src_det_dist=self._pg_params.get('src_det_dist', None)
                )
            else:
                raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")

            projection_geometries.append(geometry.to_astra()) #(astra.geom_2vec(geometry.to_astra())['Vectors'])

        return projection_geometries #np.vstack(projection_geometries)


    def rebin(self, bin_size):
        """
        Bin the projection angles using the given bin size, where bin_size is the number of 
        consecutive time intervals per bin.

        Parameters
        ----------
        bin_size : int
            The number of time intervals to group together in each bin.

        Side Effects
        ------------
        Updates self._bin_size and self._projection_geometries.
        """
        self._bin_size = bin_size
        self._num_bins = (self.num_time_intervals + bin_size - 1) // bin_size

    def unbin(self): # TODO: should this return to the initial state or a state where there is only one bin?
        """
        Revert the projection geometries to a full-view configuration.

        Side Effects
        ------------
        Updates self._bin_size and self._projection_geometries.
        """
        self._bin_size = self.num_time_intervals
        self._num_bins = 1

    def __repr__(self):
        """
        String representation of the ScanGeometry object.
        
        Returns
        -------
        str
            String representation of the ScanGeometry object.
        """
        return (
            f"ScanGeometry(\n"
            f"  num_sources={self._num_sources},\n"
            f"  sources_angles={self._sources_angles},\n"
            f"  is_rotational={self._is_rotational},\n"
            f"  num_time_intervals={self._num_time_intervals},\n"
            f"  angular_increment={self._angular_increment},\n"
            f"  custom_angle_generator={self._custom_angle_generator},\n"
            f"  pg_type={self._pg_type},\n"
            f"  pg_params={self._pg_params},\n"
            f"  bin_size={self._bin_size},\n"
            f"  num_bins={self._num_bins},\n"
            f"  projection_angles={self._projection_angles},\n"
            f")"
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

        if (
            self._sources_angles != other._sources_angles or
            self._is_rotational != other._is_rotational or
            self._num_time_intervals != other._num_time_intervals or
            self._angular_increment != other._angular_increment or
            self._custom_angle_generator != other._custom_angle_generator or
            self._pg_type != other._pg_type or
            self._pg_params != other._pg_params or
            self._bin_size != other._bin_size or
            self._num_bins != other._num_bins
        ):
            return False

        if self._projection_angles != other._projection_angles:
            return False
        if self._projection_geometries != other._projection_geometries:
            return False

        return True

    def __getitem__(self, index: Union[int, slice]):
        """
        Create and return projection geometry for bin index or a sliced scan geometry by a range of bins.

        Parameters
        ----------
        index : int or slice
            Index or range of bins.

        Returns
        -------
        Union[ts.ProjectionGeometry, ScanGeometry]
            - If int: a ProjectionGeometry object for that bin.
            - If slice: a new ScanGeometry object containing only the selected bins.
        """
        if isinstance(index, int):
            start = index * self._bin_size
            end = min(start + self._bin_size, self._num_time_intervals)

            all_angles = np.concatenate([
                pg["ProjectionAngles"] for pg in self._projection_geometries[start:end]
            ])

            # Create a new tomosipo ProjectionGeometry for this bin
            if self._pg_type == 'parallel':
                return ts.parallel(
                    angles=all_angles,
                    shape=self._pg_params.get('shape', 1),
                    size=self._pg_params.get('size', None)
                )
            elif self._pg_type == 'cone':
                return ts.cone(
                    angles=all_angles,
                    shape=self._pg_params.get('shape', (1, 1)),
                    size=self._pg_params.get('size', None),
                    cone_angle=self._pg_params.get('cone_angle', None),
                    src_orig_dist=self._pg_params.get('src_orig_dist', None),
                    src_det_dist=self._pg_params.get('src_det_dist', None)
                )
            else:
                raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")

        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_bins)

            geom_start = start * self._bin_size
            geom_end = stop * self._bin_size
            selected_geoms = self._projection_geometries[geom_start:geom_end:self._bin_size if step == 1 else step * self._bin_size]

            sliced_scan = self.__class__.__new__(self.__class__)
            sliced_scan.__dict__.update(self.__dict__)

            sliced_scan._projection_geometries = self._projection_geometries[geom_start:geom_end]
            sliced_scan._num_bins = stop - start
            sliced_scan._num_time_intervals = len(sliced_scan._projection_geometries)

            return sliced_scan

        raise TypeError("Index must be an integer or a slice.")
 
    # Getters
    @property
    def sources_angles(self) -> Union[float, List[float]]:
        """Return a copy of the sources angles (or the value if not a list)."""
        if isinstance(self._sources_angles, list):
            return self._sources_angles.copy()
        return self._sources_angles

    @property
    def num_sources(self) -> int:
        """Return the number of sources."""
        return self._num_sources

    @property
    def is_rotational(self) -> bool:
        """Return whether the scan is rotational."""
        return self._is_rotational

    @property
    def num_time_intervals(self) -> int:
        """Return the number of time intervals (projections)."""
        return self._num_time_intervals

    @property
    def angular_increment(self) -> Optional[float]:
        """Return the angular increment (radians) used in the scan."""
        return self._angular_increment

    @property
    def custom_angle_generator(self) -> Optional[Callable]:
        """Return the custom angle generator, if provided."""
        return self._custom_angle_generator

    @property
    def pg_type(self) -> str:
        """Return the projection geometry type (e.g., 'parallel' or 'cone')."""
        return self._pg_type

    @property
    def pg_params(self) -> Dict:
        """Return a copy of the projection geometry parameters."""
        return self._pg_params.copy()

    @property
    def bin_size(self) -> float:
        """
        Return the bin size. In the current configuration this is interpreted
        as the number of consecutive time intervals per bin.
        """
        return self._bin_size

    @property
    def num_bins(self) -> Optional[int]:
        """Return the number of bins (if defined)."""
        return self._num_bins

    @property
    def projection_angles(self) -> Dict:
        """Return a copy of the projection angles dictionary."""
        return self._projection_angles.copy()

    @property
    def projection_geometries(self) -> Dict:
        """Return a copy of the projection geometries dictionary."""
        return self._projection_geometries.copy()

    
    @projection_geometries.setter
    def projection_geometries(self, value: Dict):
        """
        Set the projection geometries, ensuring that the value is a dictionary.
        
        Raises
        ------
        TypeError
            If the provided value is not a dictionary.
        """
        if not isinstance(value, dict):
            raise TypeError("projection_geometries must be a dictionary of projection geometries.")
        self._projection_geometries = value
    

