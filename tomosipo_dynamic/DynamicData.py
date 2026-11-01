# tomosipo_dynamic/dynamic_data.py
import warnings
import numpy as np
import tomosipo as ts
from typing import Optional, Callable, Any

from tomosipo_dynamic.links.dynamic_base import geometry_shape

# torch is optional
try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False

def is_dynamic_data(x):
    return isinstance(x, DynamicData)


def dynamic_data(geometry, initial_value: Any = None, *,
                 frame_fn: Optional[Callable[[int], Any]] = None,
                 time_axis: Optional[int] = None):
    if isinstance(initial_value, DynamicData):
        if geometry == initial_value.geometry:
            return initial_value
        raise ValueError("initial_value is a DynamicData with a different geometry.")
    return DynamicData(geometry, initial_value, frame_fn=frame_fn, time_axis=time_axis)


class DynamicData:
    """
    Streaming, on-the-fly dynamic data container.

    Two modes:
      - ``frame_fn`` mode  : a callable ``frame_fn(t) -> array`` is invoked on
        demand.  No frames are cached.  The callable may return a shared buffer
        (as ``DynamicOperator`` does), so callers must clone before the next
        ``frame_at`` call if they need to retain the data.
      - ``initial_value`` mode : a pre-materialized array is split into
        per-frame slices along ``time_axis`` (time-first, axis 0, by default)
        and stored in a list.  A scalar is expanded lazily into one shared
        filled buffer the first time a frame is requested, rather than
        materializing every frame up front.  Over a ScanGeometry, a 3D array
        is the raw view stream (rows, projections, cols) and is kept as given,
        frame t gathers its projections through the geometry's current bins,
        so the data follow every later rebin (``follows_binning``).

    ``y_dyn[t]`` is equivalent to ``y_dyn.frame_at(t)``.
    """

    def __init__(self, geometry,
                 initial_value: Any = None, *,
                 frame_fn: Optional[Callable[[int], Any]] = None,
                 time_axis: Optional[int] = None):
        super(DynamicData, self).__init__()
        self.geometry = geometry

        try:
            int(self.geometry.num_bins)
        except Exception as e:
            raise ValueError("geometry must expose a valid `num_bins` integer.") from e

        # Exactly one of {initial_value, frame_fn} must be provided.
        if (initial_value is None) == (frame_fn is None):
            raise ValueError("Provide exactly one of 'initial_value' or 'frame_fn'.")

        # time_axis is only meaningful with initial_value.
        if frame_fn is not None and time_axis is not None:
            raise ValueError(
                "'time_axis' has no effect when 'frame_fn' is provided; omit it."
            )

        self._frames = None     # list of arrays if initial_value is provided
        self._frame_fn = None   # callable(i) -> array if provided
        self.follows_binning = False

        if (initial_value is not None and time_axis is None
                and hasattr(geometry, 'projection_indices') and np.ndim(initial_value) == 3):
            views = initial_value
            self._frame_fn = lambda t: _gather(views, self.geometry.projection_indices[t])
            self.follows_binning = True
        elif initial_value is not None:
            arr = _as_numpy(initial_value)
            if arr.ndim == 0:
                # Constant scalar: share one lazily-built buffer across every
                # frame instead of materializing self._T copies up front.
                value = float(arr)
                cached = None

                def const_frame_fn(t):
                    nonlocal cached
                    if cached is None:
                        cached = _filled_like_geom(self.geometry[t], value)
                    return cached

                self._frame_fn = const_frame_fn
            else:
                axis = 0 if time_axis is None else time_axis
                if axis != -1:
                    arr = np.moveaxis(arr, axis, -1)
                if arr.shape[-1] != self._T:
                    raise ValueError(f"time-last size {arr.shape[-1]} != num frames {self._T}")
                self._frames = [arr[..., t] for t in range(self._T)]
        else:
            self._frame_fn = frame_fn

    @property
    def _T(self):
        return int(self.geometry.num_bins)

    def __len__(self):
        return self._T

    def __getitem__(self, t: int):
        return self.frame_at(t)

    @property
    def shape(self):
        # Materialized data shape implied by geometry
        return geometry_shape(self.geometry)

    def materialize(self, *, copy=True, dtype=None, progress=False, device=None):
        # Warn when copy=False is used with a streaming frame_fn: frame_at() may
        # return a shared buffer that is overwritten on the next call, so the
        # accumulated list would contain K references to the last frame's data.
        if not copy and self._frame_fn is not None:
            warnings.warn(
                "materialize(copy=False) with a streaming frame_fn is unsafe: "
                "frame_at() may reuse a shared buffer, causing all collected "
                "frames to reflect the last frame's data. Use copy=True (default).",
                stacklevel=2,
            )

        target_device = "cpu" if device is None else device

        # Pass 1: detach each frame from any buffer frame_at() may reuse,
        # right after fetching it and before the next call can overwrite it.
        # Cross-type coercion (numpy -> torch) and dtype are deferred to pass
        # 2, once every frame is already an independent copy.
        safe = []
        for t in range(self._T):
            if progress:
                print(f"Materializing... ({t+1}/{self._T})")
            f = self.frame_at(t)
            if _HAS_TORCH and isinstance(f, torch.Tensor):
                f = f.detach().cpu() if target_device == "cpu" else f.detach().to(target_device)
                if copy:
                    f = f.clone()
            else:
                f = np.asarray(f)
                if copy:
                    f = f.copy()
            safe.append(f)

        any_torch = _HAS_TORCH and any(isinstance(f, torch.Tensor) for f in safe)

        out = []
        for f in safe:
            if any_torch:
                if not isinstance(f, torch.Tensor):
                    f = torch.as_tensor(f)
                    if target_device != "cpu":
                        f = f.to(target_device)
                if dtype is not None:
                    f = f.to(dtype=_torch_dtype_from_numpy(dtype))
            elif dtype is not None and f.dtype != dtype:
                f = f.astype(dtype, copy=False)
            out.append(f)

        return torch.stack(out, dim=0) if any_torch else np.stack(out, axis=0)

    def frame_at(self, t: int) -> Any:
        if self._frames is not None:
            return self._frames[t]
        return self._frame_fn(t)


def _torch_dtype_from_numpy(dtype) -> "torch.dtype":
    """Map any numpy dtype to its torch equivalent without guessing attribute names."""
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype


def _as_numpy(x: Any) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        if x.is_cuda:
            warnings.warn(
                "DynamicData received a CUDA tensor as initial_value; "
                "it will be moved to CPU and stored as a numpy array. "
                "Use frame_fn for GPU-resident streaming data.",
                stacklevel=3,
            )
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _gather(views, idx):
    """Projections idx of a raw view stream (rows, projections, cols)."""
    if _HAS_TORCH and isinstance(views, torch.Tensor):
        return views[:, torch.as_tensor(idx, device=views.device)]
    return np.asarray(views)[:, idx]


def _filled_like_geom(geom, value: float) -> np.ndarray:
    tmp = ts.link(geom, None)
    return np.full_like(tmp.data, fill_value=value, dtype=tmp.data.dtype)
