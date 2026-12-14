import numpy as np
from numba import jit

from .entity_store import EntityStore
from .types import EntityType


@jit(cache=True)
def _reset_accelerations_kernel(
    accelerations: np.ndarray, dyn: np.ndarray, n: int
) -> None:
    accelerations[:n][dyn] = 0.0


@jit(cache=True)
def _integrate_euler_kernel(
    positions: np.ndarray,
    velocities: np.ndarray,
    accelerations: np.ndarray,
    dt: float,
    dyn: np.ndarray,
    n: int,
) -> None:
    velocities[:n][dyn] += accelerations[:n][dyn] * dt
    positions[:n][dyn] += velocities[:n][dyn] * dt


class Integrator:
    """Moves and rotates entities."""

    def __init__(self, store: EntityStore):
        self._store = store

    def reset_accelerations(self, dyn: np.ndarray) -> None:
        _reset_accelerations_kernel(self._store.accelerations, dyn, len(dyn))

    def move(self, dt: float, dyn: np.ndarray) -> None:
        store = self._store
        n = len(dyn)
        _integrate_euler_kernel(
            store.positions, store.velocities, store.accelerations, dt, dyn, n
        )
        rot_mask = (
            dyn
            & (store.entity_types[:n] == EntityType.BALL)
            & store.enable_rotation[:n]
        )
        if np.any(rot_mask):
            rot_idx = np.where(rot_mask)[0]
            store.orientations[rot_idx] += store.angular_velocities[rot_idx] * dt
