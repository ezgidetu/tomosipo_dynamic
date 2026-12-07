import warnings
import numpy as np
import torch
import tomosipo as ts
from typing import Optional, Callable, Any

from tomosipo_dynamic.links.dynamic_base import geometry_shape

def is_dynamic_data(x):
    return isinstance(x, DynamicData)


def dynamic_data(geometry, initial_value: Any = None, *,
                 frame_fn: Optional[Callable[[int], Any]] = None):
    if isinstance(initial_value, DynamicData):
        if geometry == initial_value.geometry:
            return initial_value
        raise ValueError("initial_value is a DynamicData with a different geometry.")
    return DynamicData(geometry, initial_value, frame_fn=frame_fn)


class DynamicData:
    """
    Streaming, on-the-fly dynamic data container.

    It can be made in two ways.

    With frame_fn, frame t is computed by frame_fn(t) each time it is read,
    and nothing is stored.  frame_fn may reuse one buffer for every frame,
    as DynamicOperator does, so copy a frame if you need it after reading
    the next one.

    With initial_value, the data are given at once.  An array of shape
    (T, ...) is split into its T frames.  A single number gives a constant
    movie, built as one frame on the first read and shared by every frame.
    Over a scan geometry, a 3D array of
    shape (rows, projections, cols) is taken as the views in the order they
    were acquired.  Frame t then picks its projections from the current time
    bins, so the data follow every later rebin (follows_binning is True).

    y[t] is the same as y.frame_at(t).
    """

    def __init__(self, geometry,
                 initial_value: Any = None, *,
                 frame_fn: Optional[Callable[[int], Any]] = None):
        self.geometry = geometry
        self.follows_binning = False

        if (initial_value is None) == (frame_fn is None):
            raise ValueError("Provide exactly one of 'initial_value' or 'frame_fn'.")

        if frame_fn is not None:
            self._frame_fn = frame_fn
        elif hasattr(geometry, 'projection_indices') and np.ndim(initial_value) == 3:
            views = initial_value
            self._frame_fn = lambda t: _gather(views, self.geometry.projection_indices[t])
            self.follows_binning = True
        elif np.ndim(initial_value) == 0:
            value = float(initial_value)
            cached = None

            def const_frame_fn(t):
                nonlocal cached
                if cached is None:
                    cached = _filled_like_geom(self.geometry[t], value)
                return cached

            self._frame_fn = const_frame_fn
        else:
            frames = list(_as_numpy(initial_value))
            if len(frames) != self._T:
                raise ValueError(f"initial_value has {len(frames)} frames, the geometry has {self._T}.")
            self._frame_fn = lambda t: frames[t]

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

    def materialize(self, *, device=None):
        device = "cpu" if device is None else device
        frames = []
        for t in range(self._T):
            f = self.frame_at(t)
            if isinstance(f, torch.Tensor):
                frames.append(f.detach().to(device).clone())
            else:
                frames.append(np.array(f))
        if isinstance(frames[0], torch.Tensor):
            return torch.stack(frames)
        return np.stack(frames)

    def frame_at(self, t: int) -> Any:
        return self._frame_fn(t)


def _as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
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
    if isinstance(views, torch.Tensor):
        return views[:, torch.as_tensor(idx, device=views.device)]
    return np.asarray(views)[:, idx]


def _filled_like_geom(geom, value: float) -> np.ndarray:
    tmp = ts.link(geom, None)
    return np.full_like(tmp.data, fill_value=value, dtype=tmp.data.dtype)
