import astra
import tomosipo as ts
import numpy as np
import warnings
import copy
from typing import Union, Optional, Dict, List, Tuple

ANGULAR_RANGE = 2*np.pi


def _normalize_pg_type(pg_type: str) -> str:
    """Normalize a geometry type string to lowercase base form."""
    pg = pg_type.lower()
    if pg.endswith('3d_vec'):
        pg = pg[:-len('3d_vec')]
    elif pg.endswith('_vec'):
        pg = pg[:-len('_vec')]
    return pg


def _normalize_det_shape(det_shape):
    """Normalize det_shape to a (rows, cols) tuple, an int n means (n, n)."""
    if det_shape is None:
        return None
    if isinstance(det_shape, (int, np.integer)):
        return (int(det_shape), int(det_shape))
    det_shape = tuple(int(s) for s in det_shape)
    if len(det_shape) == 1:
        return (det_shape[0], det_shape[0])
    if len(det_shape) != 2:
        raise ValueError(f"det_shape must be an int or a tuple of one or two ints, got {det_shape}")
    return det_shape

def _normalize_det_size(det_size):
    """Normalize det_size to a (height, width) tuple of floats, a number s means (s, s)."""
    if det_size is None:
        return None
    if isinstance(det_size, (int, float, np.number)):
        return (float(det_size), float(det_size))
    det_size = tuple(float(s) for s in det_size)
    if len(det_size) == 1:
        return (det_size[0], det_size[0])
    if len(det_size) != 2:
        raise ValueError(f"det_size must be a number or a tuple of one or two numbers, got {det_size}")
    return det_size


def is_scan(g):
    return isinstance(g, ScanGeometry)

def scan(
    *,
    source_angles: Union[float, List[float]] = 0.0,
    is_rotational: bool = True,
    num_views: int = None,
    angular_increment: Optional[float] = None,
    pg_type: str = 'parallel',
    det_shape: Optional[Union[int, Tuple[int], Tuple[int, int]]] = 1,
    det_size: Optional[Union[float, Tuple[float], Tuple[float, float]]] = None,
    pg_params: Optional[Dict] = None,
    t0: float = 0.0,
    dt: Optional[float] = None,
    timestamps: Optional[Union[List[float], np.ndarray]] = None,
    firing_offsets: Optional[Union[List[float], np.ndarray]] = None,
):
    """Create a ScanGeometry describing a time-resolved acquisition.

    Angles are in radians, times in arbitrary but consistent units (seconds
    by convention), and lengths (det_size, cone distances) in the physical
    units of the volume geometry.

    Parameters
    ----------
    source_angles : float or list of float
        Starting rotation angle of each source, in radians.  A list declares
        multiple sources firing each view.
    is_rotational : bool
        Whether the source(s) rotate between views.
    num_views : int
        Number of views, i.e. projections per source.  A view is one firing
        round of all declared sources. Defaults to 360.
    angular_increment : float
        Rotation per view, in radians. Defaults to one full rotation spread
        over the scan (2*pi / num_views) for a rotational scan, and 0
        otherwise.
    pg_type : str
        Beam geometry, 'parallel' or 'cone'.
    det_shape : int or (int, int)
        Detector pixel count as (rows, cols), an int n means (n, n).
    det_size : float or (float, float)
        Physical detector size, defaults to det_shape (unit-sized pixels).
    pg_params : dict
        Additional cone-beam parameters: 'src_orig_dist', 'src_det_dist' or 'cone_angle'.
    t0, dt : float
        Start time and view spacing.  dt defaults to 1.
    timestamps : array of float
        Explicit per-view acquisition times (overrides t0/dt).
    firing_offsets : array of float, one per source
        Firing time of each source within a view, relative to the view's
        time.  Zeros (default) mean simultaneous firing, staggered values
        describe switched source arrays.
    """
    if not (
        isinstance(source_angles, (int, float)) or
        (isinstance(source_angles, list) and all(isinstance(item, (int, float)) for item in source_angles))
    ):
        raise TypeError("source_angles must be a float or a list of floats.")
    if isinstance(source_angles, (int, float)):
        source_angles = [source_angles]

    pg_type = _normalize_pg_type(pg_type)
    det_shape = _normalize_det_shape(det_shape)

    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.ndim != 1:
            raise ValueError("timestamps must be a 1D array.")
        if num_views is not None and len(timestamps) != num_views:
            raise ValueError("len(timestamps) must equal num_views.")
        num_views = len(timestamps)

    if num_views is None:
        num_views = int(np.rad2deg(ANGULAR_RANGE))

    if angular_increment is not None and not is_rotational:
        if angular_increment != 0:
            warnings.warn("angular_increment is set but scan is non-rotational. Overriding it to 0.")
        angular_increment = 0.0

    if angular_increment is None:
        # default: one full rotation spread over the whole scan
        angular_increment = ANGULAR_RANGE / num_views if is_rotational else 0.0

    if det_size is None:
        det_size = det_shape

    return ScanGeometry(
        source_angles=source_angles,
        is_rotational=is_rotational,
        num_views=num_views,
        angular_increment=angular_increment,
        pg_type=pg_type,
        det_shape=det_shape,
        det_size=det_size,
        pg_params=pg_params,
        t0=t0,
        dt=dt,
        timestamps=timestamps,
        firing_offsets=firing_offsets,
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
    """Create a ScanGeometry from precomputed ASTRA projection vectors.

    Each row of pg_vectors is one projection. timestamps gives one
    time per row. Lengths in pg_vectors use the units of the volume
    geometry.
    """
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
        num_views=None,
        angular_increment=None,
        pg_type='parallel',
        pg_params=None,
        det_shape=None,
        det_size=None,
        t0: float = 0.0,
        dt: Optional[float] = None,
        timestamps: Optional[Union[List[float], np.ndarray]] = None,
        firing_offsets: Optional[Union[List[float], np.ndarray]] = None,
    ):
        self._source_angles = source_angles
        self._num_sources = len(source_angles)
        self._is_rotational = is_rotational
        # A "view" is one firing round of all sources, num_views (the
        # argument) counts views, i.e. projections per source.  The
        # per-firing record below counts every projection image individually.
        num_views = int(num_views)
        S = self._num_sources
        self._num_projections = num_views * S
        self._angular_increment = angular_increment
        self._pg_type = pg_type
        self._det_shape = _normalize_det_shape(det_shape)
        self._det_size = _normalize_det_size(det_size)
        self._pg_params = pg_params or {}

        # Per-source firing time offset within a view: zeros = simultaneous
        # (dual-source), staggered values = switched source arrays.
        if firing_offsets is not None:
            offs = np.asarray(firing_offsets, dtype=float)
            if offs.shape != (S,):
                raise ValueError(f"firing_offsets must have one entry per source ({S}), got shape {offs.shape}.")
        else:
            offs = np.zeros(S)
        self._firing_offsets = offs

        # Firing time of each vector row in view major, source minor order.
        # None when the times lie on one uniform grid (proj_t0, proj_dt).
        if timestamps is not None:
            # Explicit timestamps: 
            ts_arr = np.asarray(timestamps, dtype=float)
            if ts_arr.size != num_views:
                raise ValueError("timestamps length must equal num_views.")
            if np.any(np.diff(ts_arr) < 0):
                raise ValueError("timestamps must be non-decreasing.")
            row_ts = (ts_arr[:, None] + offs[None, :]).ravel()
            self._proj_timestamps = row_ts
            self._timestamps = row_ts[::S].copy()
            self._t0 = float(row_ts[0]) if row_ts.size > 0 else float(t0)
            self._dt = None
            self._proj_t0 = self._t0
            self._proj_dt = None
        elif S > 1:
            # No timestamps, several sources:
            t0f = float(t0)
            dtf = float(dt) if dt is not None else 1.0
            view_ts = t0f + np.arange(num_views, dtype=float) * dtf
            row_ts = (view_ts[:, None] + offs[None, :]).ravel()
            self._proj_timestamps = row_ts
            self._timestamps = row_ts[::S].copy()
            self._t0 = float(row_ts[0]) if row_ts.size > 0 else t0f
            self._dt = None
            self._proj_t0 = self._t0
            self._proj_dt = dtf
        else:
            # No timestamps, one source:
            self._timestamps = None
            self._t0 = float(t0) + float(offs[0])
            self._dt = float(dt) if dt is not None else 1.0
            self._proj_timestamps = None
            self._proj_t0 = self._t0
            self._proj_dt = self._dt

        # Source id of each vector row
        self._proj_sources = np.tile(np.arange(S), num_views)
        # Acquisition position of each vector row
        # so rebin regroups from the acquisition order and data can be
        # grouped exactly like the vectors.
        self._proj_index = np.arange(self._num_projections)

        self._bin_size = 1
        self._num_bins = num_views

        projection_angles = self._generate_projection_angles()
        self._projection_geometries = self._generate_projection_geometries(projection_angles)

    @classmethod
    def from_vectors(cls, pg_vectors: np.ndarray, pg_type, det_shape,
                     t0: float = 0.0, dt: Optional[float] = None,
                     timestamps: Optional[Union[List[float], np.ndarray]] = None):
        obj = cls.__new__(cls)
        obj._source_angles = None
        obj._num_sources = 1
        obj._is_rotational = None
        obj._num_projections = int(pg_vectors.shape[0])
        obj._angular_increment = None
        obj._pg_type = _normalize_pg_type(pg_type)
        obj._det_shape = _normalize_det_shape(det_shape)
        obj._det_size = None
        obj._pg_params = {}

        if timestamps is not None:
            ts_arr = np.asarray(timestamps, dtype=float)
            if ts_arr.size != obj._num_projections:
                raise ValueError("timestamps length must equal number of vectors.")
            if np.any(np.diff(ts_arr) < 0):
                raise ValueError("timestamps must be non-decreasing.")
            obj._timestamps = ts_arr
            obj._t0 = float(ts_arr[0]) if ts_arr.size > 0 else float(t0)
            obj._dt = None
            obj._proj_timestamps = ts_arr.copy()
            obj._proj_t0 = obj._t0
            obj._proj_dt = None
        else:
            obj._timestamps = None
            obj._t0 = float(t0)
            obj._dt = float(dt) if dt is not None else 1.0
            obj._proj_timestamps = None
            obj._proj_t0 = obj._t0
            obj._proj_dt = obj._dt

        # Vector scans carry no source information: one source, one firing per row.
        obj._firing_offsets = np.zeros(1)
        obj._proj_sources = np.zeros(obj._num_projections, dtype=int)
        obj._proj_index = np.arange(obj._num_projections)

        obj._bin_size = 1
        obj._num_bins = obj._num_projections
        obj._projection_geometries = {0: pg_vectors}
        obj.rebin(obj._bin_size)
        return obj

    def _generate_projection_angles(self):
        """Angle of every projection, shape (num_views, num_sources)."""
        angular_inc = (self._angular_increment if self._angular_increment is not None
                       else ANGULAR_RANGE / max(self.num_views, 1))
        # The gantry turns one angular_inc per view, and a view lasts proj_dt.
        # A source that fires firing_offsets seconds into its view is therefore
        # firing_offsets / proj_dt of one angular step further along.
        if self._is_rotational and np.any(self._firing_offsets):
            if self._proj_dt is None:
                raise ValueError(
                    "firing_offsets on a rotational scan needs dt to convert time "
                    "into angle. Pass dt instead of timestamps, or set firing_offsets to zero."
                )
            offset_frac = self._firing_offsets / self._proj_dt
        else:
            offset_frac = np.zeros(self._num_sources)
        views = np.arange(self.num_views)[:, None]
        return (np.asarray(self._source_angles) + (views + offset_frac) * angular_inc) % ANGULAR_RANGE

    def _generate_projection_geometries(self, projection_angles):
        """ASTRA vectors of each view, keyed by view index."""
        angles = projection_angles.ravel()
        if self._pg_type == 'parallel':
            geometry = ts.parallel(angles=angles, shape=self._det_shape, size=self._det_size)
        elif self._pg_type == 'cone':
            geometry = ts.cone(
                angles=angles, shape=self._det_shape, size=self._det_size,
                cone_angle=self._pg_params.get('cone_angle'),
                src_orig_dist=self._pg_params.get('src_orig_dist'),
                src_det_dist=self._pg_params.get('src_det_dist'),
            )
        else:
            raise ValueError("Invalid geometry type. Choose 'parallel' or 'cone'.")
        vectors = astra.geom_2vec(geometry.to_astra())['Vectors']
        S = self._num_sources
        return {t: vectors[t * S:(t + 1) * S] for t in range(self.num_views)}

    def rebin(self, bin_size=None, *, num_bins=None, interleaved=False, drop_last=False):
        """Regroup the projection stream into bins of bin_size views.

        bin_size counts views (firing rounds), so with S sources a bin holds bin_size * num_sources 
        projections and never splits a firing round.  With one source a view is a single projection.
        Give either bin_size or num_bins. interleaved=True deals the views round-robin over the bins 
        instead of in contiguous runs, and drop_last=True discards trailing views that do not fill a bin.
        """
        all_vectors = np.vstack([self._projection_geometries[i] for i in sorted(self._projection_geometries.keys())])
        S = self._num_sources 
        total_views = all_vectors.shape[0] // S

        if (bin_size is None) == (num_bins is None):
            raise ValueError("Specify exactly one of bin_size or num_bins.")
        if num_bins is not None:
            if not 0 < num_bins <= total_views:
                raise ValueError(f"num_bins must be between 1 and the number of views ({total_views}).")
            bin_size = total_views // num_bins
        if not 0 < bin_size <= total_views:
            raise ValueError(f"bin_size must be between 1 and the number of views ({total_views}).")
        
        n_bins = num_bins if num_bins is not None else total_views // bin_size
        n_views = n_bins * bin_size
        if n_views < total_views and not drop_last:
            raise ValueError(
                f"{total_views} views do not split evenly into {n_bins} bins of {bin_size} "
                f"views, a ragged last bin is not supported. Pass drop_last=True to "
                f"discard the trailing {total_views - n_views} view(s)."
            )
        
        if interleaved and self._proj_timestamps is None:
            # A uniform grid cannot represent the permuted order. Only single source
            # scans get here, multi-source scans store their firing times at construction.
            self._proj_timestamps = self._proj_t0 + np.arange(len(all_vectors), dtype=float) * self._proj_dt

        # Rows in acquisition order, which undoes any interleaving from a previous
        # rebin, without the dropped trailing views.
        order = np.argsort(self._proj_index)[:n_views * S]
        if interleaved:
            # Deal the views round-robin over the bins, each view keeping its S rows together.
            view_order = np.arange(n_views).reshape(bin_size, n_bins).T.ravel()
            order = order.reshape(n_views, S)[view_order].ravel()
        all_vectors = all_vectors[order]
        self._proj_index = self._proj_index[order]
        self._proj_sources = self._proj_sources[order]
        if self._proj_timestamps is not None:
            self._proj_timestamps = self._proj_timestamps[order]
        self._num_projections = n_views * S

        row_bin = bin_size * S
        self._projection_geometries = {i: all_vectors[i * row_bin:(i + 1) * row_bin]
                                       for i in range(n_bins)}
        self._bin_size = bin_size
        self._num_bins = n_bins


        # Bin times are rebuilt from the per-projection times, not from the previous
        # bin times, so repeated rebins do not drift. Each bin takes the time of its
        # first projection.
        if self._proj_timestamps is not None:
            self._timestamps = self._proj_timestamps[::row_bin].copy()
            self._t0 = float(self._timestamps[0])
            self._dt = None
        else:
            self._timestamps = None
            self._t0 = self._proj_t0
            self._dt = self._proj_dt * bin_size

    def unbin(self):
        """Return to the finest temporal binning: one view per bin
        (one projection per bin with a single source)."""
        self.rebin(1)

    def __repr__(self):
        timestamps = 'array' if self._timestamps is not None else None
        return (
            "ScanGeometry(\n"
            f"  num_sources={self._num_sources},\n"
            f"  is_rotational={self._is_rotational},\n"
            f"  num_projections={self._num_projections},\n"
            f"  angular_increment={self._angular_increment},\n"
            f"  pg_type={self._pg_type!r},\n"
            f"  det_shape={self._det_shape},\n"
            f"  det_size={self._det_size},\n"
            f"  bin_size={self._bin_size},\n"
            f"  num_bins={self._num_bins},\n"
            f"  t0={self._t0},\n"
            f"  dt={self._dt},\n"
            f"  duration={self.duration},\n"
            f"  timestamps={timestamps},\n"
            f"  source_angles={self._source_angles},\n"
            f"  firing_offsets={self._firing_offsets},\n"
            f"  pg_params={self._pg_params},\n"            
            ")"
        )


    def __eq__(self, other):
        if not isinstance(other, ScanGeometry):
            return NotImplemented
        return (
            self._pg_type == other._pg_type and
            self._det_shape == other._det_shape and
            np.array_equal(self.timestamps, other.timestamps) and
            (self._projection_geometries.keys() == other._projection_geometries.keys()) and
            all(np.array_equal(self._projection_geometries[k], other._projection_geometries[k])
                for k in self._projection_geometries)
        )


    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, int):
            if index not in self._projection_geometries:
                raise IndexError(f"Projection geometry for index {index} not found.")
            astra_type = 'parallel3d_vec' if self._pg_type == 'parallel' else 'cone_vec'
            return ts.astra.from_astra(astra.create_proj_geom(astra_type, *self._det_shape, self._projection_geometries[index]))

        elif isinstance(index, slice):
            start, stop, step = index.indices(self._num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            # Bins are contiguous groups of row_bin rows, so the slice keeps the rows of bins start to stop.
            row_bin = self._bin_size * self._num_sources
            rows = slice(start * row_bin, stop * row_bin)
            sliced = copy.copy(self)
            sliced._projection_geometries = {i: self._projection_geometries[start + i]
                                             for i in range(stop - start)}
            sliced._num_bins = stop - start
            sliced._num_projections = (stop - start) * row_bin
            sliced._proj_sources = self._proj_sources[rows].copy()
            sliced._proj_index = self._proj_index[rows].copy()
            if self._timestamps is not None:
                sliced._timestamps = self._timestamps[start:stop].copy()
                sliced._proj_timestamps = self._proj_timestamps[rows].copy()
                sliced._t0 = float(sliced._timestamps[0]) if sliced._timestamps.size > 0 else self._t0
                sliced._proj_t0 = sliced._t0
                sliced._proj_dt = None
            else:
                sliced._t0 = self._t0 + start * self._dt
                sliced._proj_t0 = self._proj_t0 + start * self._bin_size * self._proj_dt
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
        """Time from the first frame's start to the last frame's start."""
        if self._timestamps is not None:
            return float(self._timestamps[-1] - self._timestamps[0]) if self._timestamps.size > 1 else 0.0
        if self._num_bins <= 1:
            return 0.0
        return self._dt * (self._num_bins - 1)

    @property
    def timestamps(self) -> np.ndarray:
        """Start time of each frame (the time of its first firing)."""
        if self._timestamps is not None:
            return self._timestamps.copy()
        return self._t0 + np.arange(self._num_bins, dtype=float) * self._dt


    def time_to_index(self, t_sec: float) -> int:
        """Return the index of the frame whose subscan interval contains t_sec.

        Frame i spans [timestamps[i], timestamps[i+1]).  Times before the
        first frame clamp to 0, times at or after the last frame's start
        clamp to the last frame.  Only meaningful for contiguous binning.
        """
        ts = self.timestamps
        if ts.size == 0:
            return 0
        return int(np.clip(np.searchsorted(ts, t_sec, side="right") - 1, 0, ts.size - 1))

    def index_to_time(self, idx: int) -> float:
        """Return the start time of frame idx."""
        return float(self.timestamps[idx])

    # getters
    @property
    def source_angles(self) -> Optional[List[float]]:
        return None if self._source_angles is None else list(self._source_angles)

    @property
    def num_sources(self) -> int:
        return self._num_sources

    @property
    def is_rotational(self) -> Optional[bool]:  
        return self._is_rotational

    @property
    def num_projections(self) -> int:
        """Total number of projection images (firings), across all sources."""
        return self._num_projections

    @property
    def num_views(self) -> int:
        """Number of views (= num_projections / num_sources), a view is one
        firing round of all declared sources."""
        return self._num_projections // self._num_sources

    @property
    def firing_offsets(self) -> np.ndarray:
        """Per-source firing time offset within a view (zeros = simultaneous)."""
        return self._firing_offsets.copy()

    @property
    def projection_sources(self) -> np.ndarray:
        """Source id of each projection, parallel to the stacked vector order."""
        return self._proj_sources.copy()

    @property
    def projection_indices(self) -> np.ndarray:
        """Acquisition position of every projection, one row per bin, so row t
        selects frame t's projections from the raw stream, for contiguous and
        interleaved bins alike."""
        return self._proj_index.reshape(self._num_bins, -1).copy()

    @property
    def frame_centers(self) -> np.ndarray:
        """Mean acquisition time of each frame's projections."""
        times = (self._proj_timestamps if self._proj_timestamps is not None
                 else self._proj_t0 + np.arange(self._num_projections) * self._proj_dt)
        return times.reshape(self._num_bins, -1).mean(axis=1)

    @property
    def angular_increment(self) -> Optional[float]:
        return self._angular_increment

    @property
    def pg_type(self) -> str:
        return self._pg_type

    @property
    def det_shape(self) -> Tuple[int, int]:
        return self._det_shape

    @property
    def det_size(self) -> Optional[Tuple[float, float]]:
        return self._det_size

    @property
    def pg_params(self) -> Dict:
        return self._pg_params.copy()

    @property
    def bin_size(self) -> int:
        return self._bin_size

    @property
    def num_bins(self) -> int:
        return self._num_bins

    @property
    def projection_geometries(self) -> dict:
        return self._projection_geometries.copy()

