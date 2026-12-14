"""Math for points where entities touch."""

import numpy as np


def omega_cross_r(omega: np.ndarray, r_vec: np.ndarray, d: int) -> np.ndarray:
    """Compute omega x r in 2D (scalar omega along Z) or 3D (3-vector omega)."""
    if d == 2:
        return np.stack([-omega * r_vec[:, 1], omega * r_vec[:, 0]], axis=1)
    return np.cross(omega, r_vec)


def r_cross_j(r_vec: np.ndarray, j_vec: np.ndarray, d: int) -> np.ndarray:
    """Compute r x J in 2D (returns scalar Z-component) or 3D (returns 3-vector)."""
    if d == 2:
        return r_vec[:, 0] * j_vec[:, 1] - r_vec[:, 1] * j_vec[:, 0]
    return np.cross(r_vec, j_vec)
