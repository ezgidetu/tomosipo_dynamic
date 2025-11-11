# tomosipo_dynamic/dynamic_data.py
import numpy as np
import tomosipo as ts
from typing import Optional, Callable, Any

from tomosipo_dynamic.geometry.scan import is_scan as tsd_is_scan
from tomosipo_dynamic.geometry.time_stacked_volume import is_timestackedvolume as tsd_is_timestackedvolume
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

    - No caching of per-time ts.Data or frames (unless you provided initial_value,
      which is treated as immutable, pre-materialized frames).
    - y_dyn[t] == y_dyn.frame_at(t)
    - No get_data(), no to_astra(), no clear() side-effects.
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

        if (initial_value is None) == (frame_fn is None):
            raise ValueError("Provide exactly one of {initial_value, frame_fn}.")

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
        # Materialized data shape implied by geometry (no materialization performed)
        from tomosipo_dynamic.links.dynamic_base import geometry_shape        
        return geometry_shape(self.geometry)

    def materialize(self, *, copy=True, dtype=None, progress=False, device=None):
        out = []
        for t in range(self._T):
            f = self.frame_at(t)
            if _HAS_TORCH and isinstance(f, torch.Tensor):
                if device is not None:
                    f = f.to(device)
                if copy:
                    f = f.clone()
                if dtype is not None:
                    f = f.to(dtype=getattr(torch, np.dtype(dtype).name))
                out.append(f)
            else:
                arr = np.asarray(f)
                if copy:
                    arr = arr.copy()
                if dtype is not None and arr.dtype != dtype:
                    arr = arr.astype(dtype, copy=False)
                out.append(arr)
            if progress:
                print(f"Materializing... ({t+1}/{self._T})")

        if _HAS_TORCH and any(isinstance(x, torch.Tensor) for x in out):
            return torch.stack(out, dim=0)
        else:
            return np.stack(out, axis=0)
    
    def materialize_slice_stack(self, axis: str, index: int, *,
                                t_start=0, t_stop=None, t_step=1,
                                copy=True, normalize=False, dtype=None, device=None):
        axmap = {
            **{k: 1 for k in ('y', 'view', 'views', 'angle')},
            **{k: 2 for k in ('x', 'col', 'det_col')},
            **{k: 0 for k in ('z', 'row', 'det_row')},
        }
        ax = axmap.get(axis.lower())
        if ax is None:
            raise ValueError("axis ∈ {'y','view','views','angle','x','col','det_col','z','row','det_row'}")

        T = len(self)
        t_stop = T if t_stop is None else min(t_stop, T)
        times = range(t_start, t_stop, t_step)
        if not times:
            raise ValueError("Empty time range.")

        f0 = self.frame_at(times.start)
        if _HAS_TORCH and isinstance(f0, torch.Tensor) and device is not None:
            f0 = f0.to(device)

        if f0.ndim != 3:
            raise ValueError(f"Per-frame must be 3D, got {f0.shape}.")
        R, V, C = f0.shape
        sizes = (R, V, C)
        if not (0 <= index < sizes[ax]):
            raise IndexError(f"index {index} out of bounds for axis {ax} (size {sizes[ax]})")

        H, W = ((R, V) if ax == 2 else (R, C) if ax == 1 else (V, C))

        is_torch = _HAS_TORCH and isinstance(f0, torch.Tensor)
        if is_torch:
            stack = []
        else:
            stack = np.empty((len(times), H, W), dtype=(dtype or f0.dtype))

        def slc(a):
            return (a[:, :, index] if ax == 2 else a[:, index, :] if ax == 1 else a[index, :, :])

        for k, t in enumerate(times):
            s = self.frame_at(t)
            if _HAS_TORCH and isinstance(s, torch.Tensor) and device is not None:
                s = s.to(device)
            s = slc(s)
            if is_torch:
                if copy:
                    s = s.clone()
                if normalize:
                    mn = float(s.min())
                    mx = float(s.max())
                    s = (s - mn) / (mx - mn + 1e-12)
                    if dtype is not None:
                        s = s.to(dtype=getattr(torch, np.dtype(dtype).name))
                elif dtype is not None:
                    s = s.to(dtype=getattr(torch, np.dtype(dtype).name))
                stack.append(s)
            else:
                if copy:
                    s = s.copy()
                if normalize:
                    mn, mx = float(np.nanmin(s)), float(np.nanmax(s))
                    s = (s - mn) / (mx - mn + 1e-12)
                    if dtype is None:
                        s = s.astype(np.float32, copy=False)
                elif dtype is not None:
                    s = s.astype(dtype, copy=False)
                stack[k, ...] = s

        if is_torch:
            return torch.stack(stack, dim=0)
        return stack

    def frame_at(self, t: int) -> Any:
        if self._frames is not None:
            return self._frames[t]
        return self._frame_fn(t)

    def is_timestackedvolume(self):
        return tsd_is_timestackedvolume(self.geometry)

    def is_scan(self):
        return tsd_is_scan(self.geometry)

    @property
    def t0(self):
        return getattr(self.geometry, "t0", 0.0)

    @property
    def dt(self):
        return getattr(self.geometry, "dt", None)

    @property
    def duration(self):
        return getattr(self.geometry, "duration", None)

    @property
    def timestamps(self):
        return getattr(self.geometry, "timestamps", None)

def _as_numpy(x: Any) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _filled_like_geom(geom, value: float) -> np.ndarray:
    tmp = ts.link(geom, None)
    return np.full_like(tmp.data, fill_value=value, dtype=tmp.data.dtype)
