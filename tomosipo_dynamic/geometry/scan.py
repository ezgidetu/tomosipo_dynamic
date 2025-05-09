import astra
import tomosipo as ts
import numpy as np
import warnings
from tomosipo.astra import from_astra
from typing import Union, Optional, Dict, List, Tuple
# TODO: use tomosipo.types

ANGULAR_RANGE = 2*np.pi

def is_scan(g):
    return isinstance(g, ScanGeometry)

def scan(
    *,
    sources_angles: Union[float, List[float]] = 0.0,
    is_rotational: bool = True,
    num_time_intervals: int = None,
    angular_increment: Optional[float] = None,
    pg_type: str = 'parallel',
    det_shape: Optional[Union[int, Tuple[int], Tuple[int, int]]] = 1,
    det_size: Optional[Union[float, Tuple[float], Tuple[float, float]]] = None,
    pg_params: Optional[Dict] = None,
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
        Number of time intervals (i.e., number of projections). If None, defaults to np.rad2deg(ANGULAR_RANGE)
        to represent a full scan over the angular range with 1-degree intervals. 

    angular_increment : float or None, optional
        Angular step between projections in radians. If None, defaults to pi/180 
        for rotational scans, and 0.0 for non-rotational.

    pg_type : str, optional
        Type of tomosipo projection geometry to generate ('parallel' or 'cone'). Default is 'parallel'.

    det_shape : int, tuple of int, or None, optional
        Shape (number of detector elements). 

    det_size : float, tuple of float, or None, optional
        Physical detector size. If None, defaults to det_shape

    pg_params : dict or None, optional
        Additional parameters for the tomosipo projection geometry (e.g., 'cone_angle', 'src_orig_dist').

    This function is for standard geometry generation using source angles and projection parameters.
    Use `scan_vec()` for raw Astra vectors.

    Returns
    -------
    ScanGeometry
        A parameterized scan geometry object.
    """
    if not (
        isinstance(sources_angles, (int, float)) or
        (isinstance(sources_angles, list) and all(isinstance(item, (int, float)) for item in sources_angles))
    ):
        raise TypeError("sources_angles must be a float or a list of floats.")

    if isinstance(sources_angles, (int, float)):
        sources_angles = [sources_angles]

    if num_time_intervals is None:
        num_time_intervals = int(np.rad2deg(ANGULAR_RANGE))

    if angular_increment is not None and not is_rotational:
        if angular_increment != 0:
            warnings.warn("angular_increment is set but scan is non-rotational. Overriding it to 0.")
        angular_increment = 0.0

    if angular_increment is None:
        angular_increment = ANGULAR_RANGE / 180.0 if is_rotational else 0.0

    if det_size is None:
        det_size = det_shape

    return ScanGeometry(
        sources_angles=sources_angles,
        is_rotational=is_rotational,
        num_time_intervals=num_time_intervals,
        angular_increment=angular_increment,
        pg_type=pg_type,
        det_shape=det_shape,
        det_size=det_size,
        pg_params=pg_params
    )

def scan_vec(
    *,
    pg_type: str = 'parallel_vec',
    det_shape: Union[int, Tuple[int], Tuple[int, int]],
    pg_vectors: np.ndarray,
):
    """
    Create a scan geometry from raw Astra geometry vectors.

    Parameters
    ----------
    pg_type : str, optional
        Type of tomosipo projection geometry to generate ('parallel' or 'cone'). Default is 'parallel'.

    det_shape : int or tuple of int
        Detector shape 

    pg_vectors : np.ndarray
        Raw Astra-style geometry vectors 

    Returns
    -------
    ScanGeometry
        A geometry object created from raw vectors.
    """

    if pg_vectors is None:
        raise ValueError("pg_vectors must be provided.")
    if det_shape is None:
        raise ValueError("det_shape must be provided for vector-based geometry.")

    return ScanGeometry.from_vectors(
        pg_vectors=pg_vectors,
        pg_type=pg_type,
        det_shape=det_shape,
    )

class ScanGeometry:
    def __init__(
        self,
        sources_angles=0.0,
        is_rotational=True,
        num_time_intervals=180,
        angular_increment=None,
        pg_type='parallel',
        pg_params=None,
        det_shape=None,
        det_size=None,
    ):
        """
        Initialize a scan geometry from parametric description.

        Use `ScanGeometry.from_vectors(...)` to create from raw Astra vectors.
        """
        self._sources_angles = sources_angles
        self._num_sources = len(sources_angles)
        self._is_rotational = is_rotational
        self._num_time_intervals = num_time_intervals
        self._angular_increment = angular_increment
        self._pg_type = pg_type        
        self._det_shape = det_shape
        self._det_size = det_size
        self._pg_params = pg_params or {}        
        self._pg_vectors = None

        self._bin_size = 1
        self._num_bins = self._num_time_intervals

        # TODO: Discuss the initial state of the bins. Below implementation defaults to 
        # a bin_size that sweeps the ANGULAR_RANGE.
        '''
        self._bin_size = (
            self._num_sources if self._angular_increment == 0
            else int(np.ceil(ANGULAR_RANGE / self._angular_increment))
        )
        total_sweep = (self._num_time_intervals - 1) * self._angular_increment
        self._num_bins = int(total_sweep // ANGULAR_RANGE) + int(total_sweep % ANGULAR_RANGE != 0 or total_sweep==0)
        '''
        self._projection_angles = self._generate_projection_angles()
        self._projection_geometries = self._generate_projection_geometries()

    @classmethod
    def from_vectors(cls, pg_vectors: np.ndarray, pg_type, det_shape):
        """
        Construct a ScanGeometry from raw Astra vectors.

        Parameters
        ----------
        pg_vectors : np.ndarray
            Raw Astra geometry vectors (e.g., from calibration or loading).
        """
        obj = cls.__new__(cls)
        obj._sources_angles = None
        obj._num_sources = None
        obj._is_rotational = None
        obj._num_time_intervals = None
        obj._angular_increment = None
        obj._pg_type = pg_type        
        obj._det_shape = det_shape
        obj._det_size = None
        obj._pg_params = {}
        obj._pg_vectors = pg_vectors

        obj._bin_size = 1
        obj._num_bins = obj._pg_vectors.shape[0] 
        obj._projection_angles = None
        obj._projection_geometries = {0: pg_vectors}
        obj.rebin(obj._bin_size)
        return obj
       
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

        angular_inc = self._angular_increment or (ANGULAR_RANGE / 180)  
        for t in range(self._num_time_intervals):
            angles_t = [
                ((base_angle + t * angular_inc) % ANGULAR_RANGE, s_idx)
                for s_idx, base_angle in enumerate(self._sources_angles)
            ]
            projection_angles[t] = angles_t

        return projection_angles

    def _generate_projection_geometries(self):
        """
        Generate projection geometries as raw vectors for each bin in a source-agnostic manner.

        """
        projection_geometries = {}

        for i in range(self._num_bins):
            start = i * self._bin_size
            end = min(start + self._bin_size, self._num_time_intervals)

            angles_of_bin = [
                angle
                for t in range(start, end)
                for angle, _ in self._projection_angles[t]
            ]

            if self._pg_type == 'parallel':
                geometry = ts.parallel(
                    angles=angles_of_bin,
                    shape=self._det_shape,
                    size=self._det_size
                )
            elif self._pg_type == 'cone':
                geometry = ts.cone(
                    angles=angles_of_bin,
                    shape=self._det_shape,
                    size=self._det_size,
                    cone_angle=self._pg_params.get('cone_angle', None),
                    src_orig_dist=self._pg_params.get('src_orig_dist', None),
                    src_det_dist=self._pg_params.get('src_det_dist', None)
                )
            else:
                raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")

            projection_geometries[i] = astra.geom_2vec(geometry.to_astra())['Vectors']        

        return projection_geometries #np.vstack(projection_geometries)

    def rebin(self, bin_size):
        """
        Re-bin the projection geometries.

        """
        if bin_size <= 0:
            raise ValueError("bin_size must be a positive integer.")
        
        all_vectors = np.vstack([
            self._projection_geometries[i]
            for i in sorted(self._projection_geometries.keys())
        ])
        '''
        all_angles = [
            angle
            for t in sorted(self._projection_angles)
            for angle in self._projection_angles[t]
        ]
        '''
        total_projections = all_vectors.shape[0]
        num_bins = (total_projections + bin_size - 1) // bin_size

        new_geometries = {}
        #new_angles = {}

        for i in range(num_bins):
            start = i * bin_size
            end = min((i + 1) * bin_size, total_projections)
            new_geometries[i] = all_vectors[start:end]
            #new_angles[i] = all_angles[start:end]

        self._bin_size = bin_size
        self._num_bins = num_bins
        self._projection_geometries = new_geometries
        #self._projection_angles = new_angles


    def unbin(self):
        """
        Revert projection geometries and angles to unbinned state (bin_size = 1).
        """
        self._bin_size = 1
        self._num_bins = self.num_time_intervals

        all_vectors = np.vstack([
            self._projection_geometries[i]
            for i in sorted(self._projection_geometries.keys())
        ])
        '''
        all_angles = [
            angle
            for i in sorted(self._projection_angles)
            for angle in self._projection_angles[i]
        ]
        '''
        self._projection_geometries = {}
        #self._projection_angles = {}
        for i in range(self._num_bins):
            self._projection_geometries[i] = all_vectors[i:i + 1]
            #self._projection_angles[i] = [all_angles[i]]
        
    def __repr__(self):
        """
        String representation of the ScanGeometry object.

        """
        lines = ["ScanGeometry("]

        if self._pg_vectors is not None:
            # Vector-based geometry
            num_proj = self._pg_vectors.shape[0] if isinstance(self._pg_vectors, np.ndarray) else "unknown"
            lines.extend([
                f"  pg_type={self._pg_type!r},",
                f"  det_shape={self._det_shape},",
                f"  num_projections={num_proj},",
                f"  bin_size={self._bin_size},",
                f"  num_bins={self._num_bins},"
            ])
        else:
            # Parametric geometry
            lines.extend([
                f"  num_sources={self._num_sources},",
                f"  sources_angles={self._sources_angles},",
                f"  is_rotational={self._is_rotational},",
                f"  num_time_intervals={self._num_time_intervals},",
                f"  angular_increment={self._angular_increment},",
                f"  pg_type={self._pg_type!r},",
                f"  det_shape={self._det_shape},",
                f"  det_size={self._det_size},",
                f"  pg_params={self._pg_params},",
                f"  bin_size={self._bin_size},",
                f"  num_bins={self._num_bins},"
            ])

        lines.append(")")
        return "\n".join(lines)

    def __eq__(self, other):
        """
        Compare this ScanGeometry object with another for equality by solely considering projection_geometries.
        TODO: Discuss this. The same projection_geometries may arise from for instance different number of sources.

        """
        if not isinstance(other, ScanGeometry):
            return False

        return (
            self._projection_geometries.keys() == other._projection_geometries.keys() and
            all(np.array_equal(self._projection_geometries[k], other._projection_geometries[k])
                for k in self._projection_geometries)
        )

    def __getitem__(self, index: Union[int, slice]):
        """
        Retrieve projection geometry for bin index or a sliced scan geometry by a range of bins.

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
            if index not in self._projection_geometries:
                raise IndexError(f"Projection geometry for index {index} not found.")
            
            if len(self.det_shape) == 2 and self.pg_type == "parallel":
                pg_type_astra_str = self.pg_type + "3d_vec"
            else:
                pg_type_astra_str = self.pg_type + "_vec"

            proj_geom = from_astra(astra.create_proj_geom(pg_type_astra_str, *self.det_shape, self._projection_geometries[index]))
            return proj_geom
        
        elif isinstance(index, slice): # TODO: Slicing will be implemented
            raise NotImplementedError()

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
    def pg_type(self) -> str:
        """Return the projection geometry type (e.g., 'parallel' or 'cone')."""
        return self._pg_type
    
    @property
    def det_shape(self) -> Optional[Union[int, Tuple[int], Tuple[int, int]]]:
        """Return the detector shape (number of detector elements)."""
        return self._det_shape

    @property
    def det_size(self) -> Optional[Union[float, Tuple[float], Tuple[float, float]]]:
        """Return the physical detector size."""
        return self._det_size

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
    def projection_geometries(self) -> dict:  # TODO: This getter should return geometries as tomosipo geometries not raw vectors
        """Return a copy of the projection geometries dictionary."""
        return self._projection_geometries.copy()

    @projection_geometries.setter
    def projection_geometries(self, value):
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


    

