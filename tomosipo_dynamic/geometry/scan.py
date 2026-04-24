import astra
import tomosipo as ts
import numpy as np
import warnings
from tomosipo.astra import from_astra
from typing import Union, Optional, Dict, List, Tuple

ANGULAR_RANGE = 2*np.pi


def _normalize_pg_type(pg_type: str) -> str:
    """Normalize a geometry type string to lowercase base form.

    Strips any trailing ``_vec`` or ``3d_vec`` suffix so callers can pass
    ``'Cone'``, ``'cone_vec'``, ``'parallel_vec'``, etc. and always get
    the canonical lowercase base (``'cone'``, ``'parallel'``, …).
    ``__getitem__`` appends the ASTRA-required suffix when building the
    projection geometry.
    """
    pg = pg_type.lower()
    if pg.endswith('3d_vec'):
        pg = pg[:-len('3d_vec')]
    elif pg.endswith('_vec'):
        pg = pg[:-len('_vec')]
    return pg


def is_scan(g):
    return isinstance(g, ScanGeometry)

def scan(
    *,
    source_angles: Union[float, List[float]] = 0.0,
    is_rotational: bool = True,
    num_projections: int = None,
    angular_increment: Optional[float] = None,
    pg_type: str = 'parallel',
    det_shape: Optional[Union[int, Tuple[int], Tuple[int, int]]] = 1,
    det_size: Optional[Union[float, Tuple[float], Tuple[float, float]]] = None,
    pg_params: Optional[Dict] = None,
    t0: float = 0.0,
    dt: Optional[float] = None,
    timestamps: Optional[Union[List[float], np.ndarray]] = None,
):
    if not (
        isinstance(source_angles, (int, float)) or
        (isinstance(source_angles, list) and all(isinstance(item, (int, float)) for item in source_angles))
    ):
        raise TypeError("source_angles must be a float or a list of floats.")
    if isinstance(source_angles, (int, float)):
        source_angles = [source_angles]

    pg_type = _normalize_pg_type(pg_type)

    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.ndim != 1:
            raise ValueError("timestamps must be a 1D array.")
        if num_projections is not None and len(timestamps) != num_projections:
            raise ValueError("len(timestamps) must equal num_projections.")
        num_projections = len(timestamps)

    if num_projections is None:
        num_projections = int(np.rad2deg(ANGULAR_RANGE))

    if angular_increment is not None and not is_rotational:
        if angular_increment != 0:
            warnings.warn("angular_increment is set but scan is non-rotational. Overriding it to 0.")
        angular_increment = 0.0

    if angular_increment is None:
        angular_increment = ANGULAR_RANGE / 180.0 if is_rotational else 0.0

    if det_size is None:
        det_size = det_shape

    return ScanGeometry(
        source_angles=source_angles,
        is_rotational=is_rotational,
        num_projections=num_projections,
        angular_increment=angular_increment,
        pg_type=pg_type,
        det_shape=det_shape,
        det_size=det_size,
        pg_params=pg_params,
        t0=t0,
        dt=dt,
        timestamps=timestamps,
    )

def scan_vec(
    *,
    pg_type: str = 'parallel',
    det_shape: Union[int, Tuple[int], Tuple[int, int]],
    pg_vectors: np.ndarray,
    t0: float = 0.0,
    dt: Optional[float] = None,
    timestamps: Optional[Union[List[float], np.ndarray]] = None,
):
    if pg_vectors is None:
        raise ValueError("pg_vectors must be provided.")
    if det_shape is None:
        raise ValueError("det_shape must be provided for vector-based geometry.")
    return ScanGeometry.from_vectors(
        pg_vectors=pg_vectors,
        pg_type=pg_type,
        det_shape=det_shape,
        t0=t0,
        dt=dt,
        timestamps=timestamps,
    )

class ScanGeometry:
    def __init__(
        self,
        source_angles=0.0,
        is_rotational=True,
        num_projections=None,
        angular_increment=None,
        pg_type='parallel',
        pg_params=None,
        det_shape=None,
        det_size=None,
        t0: float = 0.0,
        dt: Optional[float] = None,
        timestamps: Optional[Union[List[float], np.ndarray]] = None,
    ):
        self._source_angles = source_angles
        self._num_sources = len(source_angles)
        self._is_rotational = is_rotational
        self._num_projections = int(num_projections)
        self._angular_increment = angular_increment
        self._pg_type = pg_type
        self._det_shape = det_shape
        self._det_size = det_size
        self._pg_params = pg_params or {}

        if timestamps is not None:
            ts_arr = np.asarray(timestamps, dtype=float)
            if ts_arr.size != self._num_projections:
                raise ValueError("timestamps length must equal num_projections.")
            self._timestamps = ts_arr
            self._t0 = float(ts_arr[0]) if ts_arr.size > 0 else float(t0)
            self._dt = None
        else:
            self._timestamps = None
            self._t0 = float(t0)
            self._dt = float(dt) if dt is not None else 1.0

        self._bin_size = 1
        self._num_bins = self._num_projections

        self._projection_angles = self._generate_projection_angles()
        self._projection_geometries = self._generate_projection_geometries()
        self._projection_angles = None

    @classmethod
    def from_vectors(cls, pg_vectors: np.ndarray, pg_type, det_shape,
                     t0: float = 0.0, dt: Optional[float] = None,
                     timestamps: Optional[Union[List[float], np.ndarray]] = None):
        obj = cls.__new__(cls)
        obj._source_angles = None
        obj._num_sources = None
        obj._is_rotational = None
        obj._num_projections = int(pg_vectors.shape[0])
        obj._angular_increment = None
        obj._pg_type = _normalize_pg_type(pg_type)
        obj._det_shape = det_shape
        obj._det_size = None
        obj._pg_params = {}

        if timestamps is not None:
            ts_arr = np.asarray(timestamps, dtype=float)
            if ts_arr.size != obj._num_projections:
                raise ValueError("timestamps length must equal number of vectors.")
            obj._timestamps = ts_arr
            obj._t0 = float(ts_arr[0]) if ts_arr.size > 0 else float(t0)
            obj._dt = None
        else:
            obj._timestamps = None
            obj._t0 = float(t0)
            obj._dt = float(dt) if dt is not None else 1.0

        obj._bin_size = 1
        obj._num_bins = obj._num_projections
        obj._projection_angles = None
        obj._projection_geometries = {0: pg_vectors}
        obj.rebin(obj._bin_size)
        return obj

    def _generate_projection_angles(self):
        projection_angles = {}
        angular_inc = self._angular_increment or (ANGULAR_RANGE / 180)
        for t in range(self._num_projections):
            angles_t = [((base_angle + t * angular_inc) % ANGULAR_RANGE, s_idx)
                        for s_idx, base_angle in enumerate(self._source_angles)]
            projection_angles[t] = angles_t
        return projection_angles

    def _generate_projection_geometries(self):
        projection_geometries = {}
        for i in range(self._num_bins):
            start = i * self._bin_size
            end = min(start + self._bin_size, self._num_projections)
            angles_of_bin = [angle for t in range(start, end) for angle, _ in self._projection_angles[t]]
            if self._pg_type == 'parallel':
                geometry = ts.parallel(angles=angles_of_bin, shape=self._det_shape, size=self._det_size)
            elif self._pg_type == 'cone':
                geometry = ts.cone(
                    angles=angles_of_bin, shape=self._det_shape, size=self._det_size,
                    cone_angle=self._pg_params.get('cone_angle', None),
                    src_orig_dist=self._pg_params.get('src_orig_dist', None),
                    src_det_dist=self._pg_params.get('src_det_dist', None)
                )
            else:
                raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")
            projection_geometries[i] = astra.geom_2vec(geometry.to_astra())['Vectors']
        return projection_geometries

    def rebin(self, bin_size=None, *, num_bins=None, interleaved=False):
        all_vectors = np.vstack([self._projection_geometries[i] for i in sorted(self._projection_geometries.keys())])
        total_projections = all_vectors.shape[0]
        if bin_size is not None and num_bins is not None:
            raise ValueError("Specify either bin_size or num_bins, not both.")
        if num_bins is not None:
            if num_bins <= 0:
                raise ValueError("num_bins must be a positive integer.")
            bin_size = (total_projections + num_bins - 1) // num_bins
        if bin_size is None:
            raise ValueError("Specify either bin_size or num_bins.")
        if bin_size <= 0:
            raise ValueError("bin_size must be a positive integer.")
        if interleaved and total_projections % bin_size != 0:
            raise ValueError(
                f"interleaved=True requires num_projections ({total_projections}) "
                f"to be exactly divisible by bin_size ({bin_size})."
            )
        n_bins = total_projections // bin_size if interleaved else (total_projections + bin_size - 1) // bin_size
        new_geometries = {}
        for i in range(n_bins):
            if interleaved:
                new_geometries[i] = all_vectors[i::n_bins]
            else:
                start = i * bin_size
                end = min((i + 1) * bin_size, total_projections)
                new_geometries[i] = all_vectors[start:end]
        self._bin_size = bin_size
        self._num_bins = n_bins
        self._projection_geometries = new_geometries
        if bin_size > 1:
            self._angular_increment = None
        if self._timestamps is not None:
            if interleaved:
                self._timestamps = self._timestamps[:n_bins].copy()
            else:
                self._timestamps = self._timestamps[::bin_size][:n_bins].copy()
            self._t0 = float(self._timestamps[0]) if self._timestamps.size > 0 else self._t0
        elif self._dt is not None and not interleaved:
            self._dt = self._dt * bin_size

    def unbin(self):
        all_vectors = np.vstack([self._projection_geometries[i] for i in sorted(self._projection_geometries.keys())])
        total = all_vectors.shape[0]
        self._bin_size = 1
        self._num_bins = total
        self._projection_geometries = {i: all_vectors[i:i + 1] for i in range(total)}

    def __repr__(self):
        lines = ["ScanGeometry("]
        lines.extend([
            f"  num_sources={self._num_sources},",
            f"  is_rotational={self._is_rotational},",
            f"  num_projections={self._num_projections},",
            f"  angular_increment={self._angular_increment},",
            f"  pg_type={self._pg_type!r},",
            f"  det_shape={self._det_shape},",
            f"  det_size={self._det_size},",
            f"  bin_size={self._bin_size},",
            f"  num_bins={self._num_bins},",
            f"  t0={self._t0},",
            f"  dt={self._dt},",
            f"  duration={self.duration},",
            f"  timestamps={'array' if self._timestamps is not None else None},",
        ])
        lines.append(")")
        return "\n".join(lines)

    def __eq__(self, other):
        if not isinstance(other, ScanGeometry):
            return False
        return (
            self._projection_geometries.keys() == other._projection_geometries.keys() and
            all(np.array_equal(self._projection_geometries[k], other._projection_geometries[k])
                for k in self._projection_geometries)
        )

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, int):
            if index not in self._projection_geometries:
                raise IndexError(f"Projection geometry for index {index} not found.")
            if len(self.det_shape) == 2 and self.pg_type == "parallel":
                pg_type_astra_str = self.pg_type + "3d_vec"
            else:
                pg_type_astra_str = self.pg_type + "_vec"
            proj_geom = from_astra(astra.create_proj_geom(pg_type_astra_str, *self.det_shape, self._projection_geometries[index]))
            return proj_geom
        
        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")

            sliced = self.__class__.__new__(self.__class__)

            # fields inherited unchanged from parent
            sliced._source_angles    = self._source_angles
            sliced._num_sources      = self._num_sources
            sliced._is_rotational    = self._is_rotational
            sliced._angular_increment = self._angular_increment
            sliced._pg_type          = self._pg_type
            sliced._det_shape        = self._det_shape
            sliced._det_size         = self._det_size
            sliced._pg_params        = self._pg_params
            sliced._bin_size         = self._bin_size

            # fields updated for this slice
            sliced._projection_geometries = {i: self._projection_geometries[start + i]
                                             for i in range(stop - start)}
            sliced._num_bins         = stop - start
            sliced._num_projections  = (stop - start) * self._bin_size
            sliced._projection_angles = None

            if self._timestamps is not None:
                sliced._timestamps = self._timestamps[start:stop].copy()
                sliced._t0 = float(sliced._timestamps[0]) if sliced._timestamps.size > 0 else self._t0
                sliced._dt = None
            else:
                sliced._timestamps = None
                sliced._t0 = self._t0 + start * (self._dt or 0.0)
                sliced._dt = self._dt

            return sliced
        
        raise TypeError("Index must be an integer or a slice.")

    # Time helpers
    @property
    def t0(self) -> float:
        return self._t0

    @property
    def dt(self) -> Optional[float]:
        return self._dt

    @property
    def duration(self) -> float:
        if self._timestamps is not None:
            return float(self._timestamps[-1] - self._timestamps[0]) if self._timestamps.size > 1 else 0.0
        if self._dt is None or self._num_bins <= 1:
            return 0.0
        return self._dt * (self._num_bins - 1)

    @property
    def timestamps(self) -> np.ndarray:
        if self._timestamps is not None:
            return self._timestamps.copy()
        if self._num_bins <= 0:
            return np.asarray([], dtype=float)
        return self._t0 + np.arange(self._num_bins, dtype=float) * float(self._dt or 0.0)

    def time_to_index(self, t_sec: float) -> int:
        ts = self.timestamps
        if ts.size == 0:
            return 0
        idx = int(np.clip(np.searchsorted(ts, t_sec, side="left"), 0, ts.size - 1))
        if idx > 0 and idx < ts.size:
            if abs(ts[idx] - t_sec) >= abs(t_sec - ts[idx - 1]):
                idx = idx - 1
        return idx

    def index_to_time(self, idx: int) -> float:
        ts = self.timestamps
        return float(ts[int(np.clip(idx, 0, ts.size - 1))])

    # getters
    @property
    def source_angles(self) -> Union[float, List[float]]:
        if isinstance(self._source_angles, list):
            return self._source_angles.copy()
        return self._source_angles

    @property
    def num_sources(self) -> int:
        return self._num_sources

    @property
    def is_rotational(self) -> bool:
        return self._is_rotational

    @property
    def num_projections(self) -> int:
        return self._num_projections

    @property
    def angular_increment(self) -> Optional[float]:
        return self._angular_increment

    @property
    def pg_type(self) -> str:
        return self._pg_type

    @property
    def det_shape(self) -> Optional[Union[int, Tuple[int], Tuple[int, int]]]:
        return self._det_shape

    @property
    def det_size(self) -> Optional[Union[float, Tuple[float], Tuple[float, float]]]:
        return self._det_size

    @property
    def pg_params(self) -> Dict:
        return self._pg_params.copy()

    @property
    def bin_size(self) -> float:
        return self._bin_size

    @property
    def num_bins(self) -> Optional[int]:
        return self._num_bins

    @property
    def projection_angles(self) -> None:
        return None

    @property
    def projection_geometries(self) -> dict:
        return self._projection_geometries.copy()

    @projection_geometries.setter
    def projection_geometries(self, value):
        if not isinstance(value, dict):
            raise TypeError("projection_geometries must be a dictionary of projection geometries.")
        self._projection_geometries = value
