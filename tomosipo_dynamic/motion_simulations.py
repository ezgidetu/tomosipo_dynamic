# motion_simulations.py
from __future__ import annotations
import numpy as np

def xsweep_with_z_oscillation(
    T: int,
    im_shape: tuple[int, int, int],   # (Nx, Ny, Nz) in voxels, NumPy axis convention
    *,
    x_start: float | None = None,     # +x_start (left) → −x_start (right)
    x_margin_frac: float = 0.15,      # keep margin so object stays in FOV
    z_amp: float = 8.0,               # peak z oscillation (vox)
    z_cycles: float = 1.0,            # up-down cycles across the sequence
    z_phase: float = 0.0,             # radians
    y_const: float = 0.0,             # stationary y
    clip_to_fov: bool = True,         # clamp z_amp to not leave FOV
) -> np.ndarray:
    """
    Build a translation trajectory that sweeps in +x→-x while oscillating in z.
    Returns (T, 3) translations in **(tx, ty, tz)**.

    Example:
      traj = xsweep_with_z_oscillation(50, (501, 501, 501), z_amp=8.0)
      # traj.shape == (50, 3) in (tx, ty, tz)
    """
    Nx, Ny, Nz = map(float, im_shape)
    s = np.linspace(0.0, 1.0, int(T))

    # X sweep with margin
    half_x = Nx / 2.0
    x_margin = max(1.0, x_margin_frac * half_x)
    if x_start is None:
        x_start = half_x - x_margin  # start near left edge but inside FOV
    x_traj = x_start * (1.0 - 2.0 * s)  # linear left→right ( +x → −x )

    # Z oscillation with optional FOV clipping
    half_z = Nz / 2.0
    z_margin = max(1.0, x_margin_frac * half_z)
    if clip_to_fov:
        z_amp = np.sign(z_amp) * min(abs(z_amp), max(1.0, half_z - z_margin))
    z_traj = z_amp * np.sin(2.0 * np.pi * z_cycles * s + z_phase)

    # Y constant
    y_traj = np.full_like(x_traj, float(y_const))

    return np.stack([z_traj, y_traj, x_traj], axis=1).astype(np.float32)
