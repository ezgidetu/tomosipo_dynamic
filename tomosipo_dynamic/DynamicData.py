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
                 time_axis: int = -1):
    if isinstance(initial_value, DynamicData):
        if geometry is initial_value.geometry:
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
      - ``initial_value`` mode : a pre-materialized array or scalar is split
        into per-frame slices along ``time_axis`` and stored in a list.

    ``y_dyn[t]`` is equivalent to ``y_dyn.frame_at(t)``.
    """

    def __init__(self, geometry,
                 initial_value: Any = None, *,
                 frame_fn: Optional[Callable[[int], Any]] = None,
                 time_axis: int = -1):
        super(DynamicData, self).__init__()
        self.geometry = geometry

        try:
            self._T = int(self.geometry.num_bins)
        except Exception as e:
            raise ValueError("geometry must expose a valid `num_bins` integer.") from e

        # Exactly one of {initial_value, frame_fn} must be provided.
        if (initial_value is None) == (frame_fn is None):
            raise ValueError("Provide exactly one of 'initial_value' or 'frame_fn'.")

        # time_axis is only meaningful with initial_value.
        if frame_fn is not None and time_axis != -1:
            raise ValueError(
                "'time_axis' has no effect when 'frame_fn' is provided; "
                "omit it or pass time_axis=-1."
            )

        self._frames = None     # list of arrays if initial_value is provided
        self._frame_fn = None   # callable(i) -> array if provided

        if initial_value is not None:
            arr = _as_numpy(initial_value)
            if arr.ndim == 0:
                # constant scalar -> expand into per-time arrays shaped like the per-time geometry
                self._frames = [_filled_like_geom(self.geometry[t], float(arr)) for t in range(self._T)]
            else:
                if time_axis != -1:
                    arr = np.moveaxis(arr, time_axis, -1)
                if arr.shape[-1] != self._T:
                    raise ValueError(f"time-last size {arr.shape[-1]} != num frames {self._T}")
                self._frames = [arr[..., t] for t in range(self._T)]
        else:
            self._frame_fn = frame_fn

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

        out = []
        for t in range(self._T):
            if progress:
                print(f"Materializing... ({t+1}/{self._T})")
            f = self.frame_at(t)

            if _HAS_TORCH and isinstance(f, torch.Tensor):
                if target_device == "cpu":
                    f = f.detach().cpu()
                else:
                    f = f.detach().to(target_device)

                if dtype is not None:
                    torch_dtype = getattr(torch, np.dtype(dtype).name)
                    f = f.to(dtype=torch_dtype)

                if copy:
                    f = f.clone()

                out.append(f)

            else:
                arr = np.asarray(f)
                if dtype is not None and arr.dtype != dtype:
                    arr = arr.astype(dtype, copy=False)
                if copy:
                    arr = arr.copy()
                out.append(arr)

        if _HAS_TORCH and any(isinstance(x, torch.Tensor) for x in out):
            return torch.stack(out, dim=0)
        else:
            return np.stack(out, axis=0)

    def frame_at(self, t: int) -> Any:
        if self._frames is not None:
            return self._frames[t]
        return self._frame_fn(t)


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


def _filled_like_geom(geom, value: float) -> np.ndarray:
    tmp = ts.link(geom, None)
    return np.full_like(tmp.data, fill_value=value, dtype=tmp.data.dtype)
