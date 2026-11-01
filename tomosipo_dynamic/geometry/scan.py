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
        round of all declared sources.  Defaults to 360.
    angular_increment : float
        Rotation per view, in radians.  Defaults to one full rotation spread
        over the scan (2*pi / num_views) for a rotational scan, and 0
        otherwise.
    pg_type : str
        Beam geometry, 'parallel' or 'cone'.
    det_shape : int or (int, int)
        Detector pixel count as (rows, cols), an int n means (n, n).
    det_size : float or (float, float)
        Physical detector size, defaults to det_shape (unit-sized pixels).
    pg_params : dict
        Cone-beam parameters: 'src_orig_dist', 'src_det_dist' or 'cone_angle'.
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

    Each vector row is one projection (one firing), ``timestamps`` (same
    time units as t0/dt, seconds by convention) is per row.  Lengths inside
    ``pg_vectors`` are in the physical units of the volume geometry.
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
        self._det_size = det_size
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

        # Immutable per-firing time record, one entry per vector row
        # (view-major, source-minor), kept parallel to the stacked vector
        # order, rebin/unbin re-derive the per-bin timeline from it.
        if timestamps is not None:
            ts_arr = np.asarray(timestamps, dtype=float)
            if ts_arr.size != num_views:
                raise ValueError("timestamps length must equal num_views.")
            row_ts = (ts_arr[:, None] + offs[None, :]).ravel()
            self._proj_timestamps = row_ts
            self._timestamps = row_ts[::S].copy()
            self._t0 = float(row_ts[0]) if row_ts.size > 0 else float(t0)
            self._dt = None
            self._proj_t0 = self._t0
            self._proj_dt = None
        elif S > 1:
            # A per-row uniform grid cannot represent repeated/staggered view
            # times, materialize the per-firing timestamps up front.  The
            # view grid itself is still uniform, so proj_dt is kept (not
            # None) as the rotation-rate reference for firing_offsets.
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
            self._timestamps = None
            self._t0 = float(t0) + float(offs[0])
            self._dt = float(dt) if dt is not None else 1.0
            self._proj_timestamps = None
            self._proj_t0 = self._t0
            self._proj_dt = self._dt

        # Source id of each vector row, parallel to the vector order.
        self._proj_sources = np.tile(np.arange(S), num_views)
        # Acquisition position of each vector row, parallel to the vector
        # order, so rebin regroups from the acquisition order and data can be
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
        obj._num_sources = None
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
        projection_angles = {}
        angular_inc = (self._angular_increment if self._angular_increment is not None
                       else ANGULAR_RANGE / max(self.num_views, 1))
        # A source firing partway through a view has rotated further by the
        # time it actually fires, convert its firing_offsets (a time delta)
        # into the fraction of a view's rotation it accrues.
        if self._is_rotational and np.any(self._firing_offsets):
            if self._proj_dt is None:
                raise ValueError(
                    "firing_offsets has no defined angular meaning for a "
                    "rotational scan under explicit, non-uniform timestamps "
                    "(there is no rotation rate to convert an offset into an "
                    "angle). Use uniform dt, or leave firing_offsets at zero."
                )
            offset_frac = self._firing_offsets / self._proj_dt
        else:
            offset_frac = np.zeros(self._num_sources)
        for t in range(self.num_views):
            angles_t = [(((base_angle + (t + offset_frac[s_idx]) * angular_inc) % ANGULAR_RANGE), s_idx)
                        for s_idx, base_angle in enumerate(self._source_angles)]
            projection_angles[t] = angles_t
        return projection_angles

    def _generate_projection_geometries(self, projection_angles):
        projection_geometries = {}
        for i in range(self._num_bins):
            start = i * self._bin_size
            end = min(start + self._bin_size, self.num_views)
            angles_of_bin = [angle for t in range(start, end) for angle, _ in projection_angles[t]]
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

    def rebin(self, bin_size=None, *, num_bins=None, interleaved=False, drop_last=False):
        """Regroup the projection stream into bins of ``bin_size`` views.

        ``bin_size`` counts views (firing rounds), so with S sources a bin
        holds ``bin_size * num_sources`` projections and never splits a
        firing round.  With one source a view is a single projection.
        """
        all_vectors = np.vstack([self._projection_geometries[i] for i in sorted(self._projection_geometries.keys())])
        # Back to the acquisition order first, so a rebin never compounds an
        # earlier interleaved permutation.
        order = np.argsort(self._proj_index, kind='stable')
        all_vectors = all_vectors[order]
        self._proj_index = self._proj_index[order]
        self._proj_sources = self._proj_sources[order]
        if self._proj_timestamps is not None:
            self._proj_timestamps = self._proj_timestamps[order]
        S = self._num_sources or 1
        total_views = all_vectors.shape[0] // S
        if bin_size is not None and num_bins is not None:
            raise ValueError("Specify either bin_size or num_bins, not both.")
        if num_bins is not None:
            if num_bins <= 0:
                raise ValueError("num_bins must be a positive integer.")
            bin_size = total_views // num_bins
        if bin_size is None:
            raise ValueError("Specify either bin_size or num_bins.")
        if bin_size <= 0:
            raise ValueError("bin_size must be a positive integer.")
        remainder = total_views % bin_size
        if remainder != 0:
            if not drop_last:
                raise ValueError(
                    f"bin_size ({bin_size}) does not divide the number of "
                    f"views ({total_views}), a ragged last bin is not supported. "
                    f"Pass drop_last=True to discard the trailing {remainder} "
                    f"view(s), or choose a dividing bin_size."
                )
            # Explicitly drop the remainder
            total_views -= remainder
            all_vectors = all_vectors[:total_views * S]
            if self._proj_timestamps is not None:
                self._proj_timestamps = self._proj_timestamps[:total_views * S].copy()
            self._proj_sources = self._proj_sources[:total_views * S].copy()
            self._proj_index = self._proj_index[:total_views * S].copy()
            self._num_projections = total_views * S
        n_bins = total_views // bin_size
        # Re-derive the timeline from the per-firing record, like the vectors,
        # so repeated rebinning does not compound.  A bin's timestamp is that
        # of its first firing.
        if self._proj_timestamps is None and interleaved:
            # A uniform grid cannot represent the permuted order (S == 1 here,
            # multi-source scans materialize at construction).
            self._proj_timestamps = (self._proj_t0 +
                                     np.arange(total_views, dtype=float) * self._proj_dt)
        if interleaved:
            # Round-robin over views, each carrying its S rows, one view
            # permutation drives vectors, timestamps and sources alike.
            view_order = np.concatenate([np.arange(total_views)[i::n_bins] for i in range(n_bins)])
            row_order = (view_order[:, None] * S + np.arange(S)).ravel()
            all_vectors = all_vectors[row_order]
            self._proj_timestamps = self._proj_timestamps[row_order]
            self._proj_sources = self._proj_sources[row_order]
            self._proj_index = self._proj_index[row_order]
        row_bin = bin_size * S
        self._projection_geometries = {i: all_vectors[i * row_bin:(i + 1) * row_bin]
                                       for i in range(n_bins)}
        self._bin_size = bin_size
        self._num_bins = n_bins
        if bin_size > 1:
            self._angular_increment = None
        if self._proj_timestamps is not None:
            self._timestamps = self._proj_timestamps[::row_bin].copy()
            self._t0 = float(self._timestamps[0]) if self._timestamps.size > 0 else self._t0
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
            S = self._num_sources or 1
            row_bin = self._bin_size * S
            sliced._projection_geometries = {i: self._projection_geometries[start + i]
                                             for i in range(stop - start)}
            sliced._num_bins         = stop - start
            sliced._num_projections  = (stop - start) * row_bin
            sliced._firing_offsets   = self._firing_offsets
            # bins are contiguous row_bin groups in vector order, so the
            # slice's rows are [start*row_bin, stop*row_bin)
            sliced._proj_sources = self._proj_sources[start * row_bin:stop * row_bin].copy()
            sliced._proj_index = self._proj_index[start * row_bin:stop * row_bin].copy()

            if self._timestamps is not None:
                sliced._timestamps = self._timestamps[start:stop].copy()
                sliced._t0 = float(sliced._timestamps[0]) if sliced._timestamps.size > 0 else self._t0
                sliced._dt = None
                sliced._proj_timestamps = self._proj_timestamps[start * row_bin:
                                                                stop * row_bin].copy()
                sliced._proj_t0 = sliced._t0
                sliced._proj_dt = None
            else:
                sliced._timestamps = None
                sliced._t0 = self._t0 + start * (self._dt or 0.0)
                sliced._dt = self._dt
                sliced._proj_timestamps = None
                sliced._proj_t0 = self._proj_t0 + start * self._bin_size * self._proj_dt
                sliced._proj_dt = self._proj_dt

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
        """Start time of each frame (the time of its first firing)."""
        if self._timestamps is not None:
            return self._timestamps.copy()
        if self._num_bins <= 0:
            return np.asarray([], dtype=float)
        return self._t0 + np.arange(self._num_bins, dtype=float) * float(self._dt or 0.0)

    def time_to_index(self, t_sec: float) -> int:
        """Return the index of the frame whose subscan interval contains t_sec.

        Frame i spans [timestamps[i], timestamps[i+1]).  Times before the
        first frame clamp to 0, times at or after the last frame's start
        clamp to the last frame.
        """
        ts = self.timestamps
        if ts.size == 0:
            return 0
        return int(np.clip(np.searchsorted(ts, t_sec, side="right") - 1, 0, ts.size - 1))

    def index_to_time(self, idx: int) -> float:
        """Return the start time of frame idx (clamped to the valid range)."""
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
        """Total number of projection images (firings), across all sources."""
        return self._num_projections

    @property
    def num_views(self) -> int:
        """Number of views (= num_projections / num_sources), a view is one
        firing round of all declared sources."""
        return self._num_projections // (self._num_sources or 1)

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
    def projection_geometries(self) -> dict:
        return self._projection_geometries.copy()

    @projection_geometries.setter
    def projection_geometries(self, value):
        if not isinstance(value, dict):
            raise TypeError("projection_geometries must be a dictionary of projection geometries.")
        self._projection_geometries = value
