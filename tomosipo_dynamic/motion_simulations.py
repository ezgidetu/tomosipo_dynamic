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


def within_fov_oscillation(
    T: int,
    *,
    x_right: float = 33.0,    # starting offset to the right (clips ~6 boundary vox on right)
    x_left: float = 33.0,     # ending offset to the left  (clips ~6 boundary vox on left)
    z_amp: float = 4.0,       # z oscillation amplitude (vox); clips ~4 boundary voxels
    z_cycles: float = 3.0,    # faster z oscillation (like K20's z oscillation)
    z_phase: float = 0.0,
    y_const: float = 0.0,     # constant y offset (like K20's y_const=0)
) -> np.ndarray:
    """
    Sweep-plus-oscillation trajectory that mirrors xsweep_with_z_oscillation in
    structure, scaled to the walnut's tight margins.

    Designed for the 501³ walnut volume (z fills [0,500], y in [36,484], x in [27,500]).
    With default parameters:
      tx ∈ [+3, -27]  (right→left sweep; ~3 vox right clipping at start, negligible)
      tz ∈ [-4, +4]  (small oscillation; clips ~4 boundary voxels — negligible visually)
      ty = 0         (stationary y, like K20)

    Returns (T, 3) translations in (tz, ty, tx).
    """
    s = np.linspace(0.0, 1.0, int(T), endpoint=False)
    # Linear sweep: +x_right → -x_left (right to left, longer path than FOV allows cleanly)
    tx = x_right - (x_right + x_left) * s
    tz = z_amp * np.sin(2.0 * np.pi * z_cycles * s + z_phase)
    ty = np.full(int(T), float(y_const))
    return np.stack([tz, ty, tx], axis=1).astype(np.float32)
