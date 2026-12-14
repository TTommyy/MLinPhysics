import numpy as np

from .constants import EPS
from .contact import omega_cross_r, r_cross_j
from .entity_store import EntityStore
from .types import EntityType


class Boundaries:
    """Keeps balls inside the walls."""

    def __init__(self, store: EntityStore):
        self._store = store

    def resolve(self, bounds: tuple[float, ...], friction_enabled: bool) -> None:
        store = self._store
        n = store.count
        ball_mask = store.dynamic_mask[:n] & (store.entity_types[:n] == EntityType.BALL)
        ball_indices = np.where(ball_mask)[0]
        if len(ball_indices) == 0:
            return

        radii = store.type_properties[EntityType.BALL]["radius"][ball_indices]

        for axis, bound in enumerate(bounds):
            low_collision = store.positions[ball_indices, axis] - radii < 0.0
            if low_collision.any():
                hit = ball_indices[low_collision]
                store.positions[hit, axis] = radii[low_collision]
                self._bounce(hit, axis, -1.0, friction_enabled)

            high_collision = store.positions[ball_indices, axis] + radii > bound
            if high_collision.any():
                hit = ball_indices[high_collision]
                store.positions[hit, axis] = bound - radii[high_collision]
                self._bounce(hit, axis, 1.0, friction_enabled)

    def _bounce(
        self, hit: np.ndarray, axis: int, side: float, friction_enabled: bool
    ) -> None:
        """``side`` is the direction of the wall along ``axis``: -1 or 1."""
        store = self._store
        approach = side * store.velocities[hit, axis]
        store.velocities[hit, axis] *= -store.restitutions[hit]
        if friction_enabled:
            impulses = (1.0 + store.restitutions[hit]) * np.maximum(approach, 0.0)
            self._apply_friction(hit, axis, side, impulses)

    def _apply_friction(
        self, hit: np.ndarray, axis: int, side: float, impulses: np.ndarray
    ) -> None:
        """Slow down the point that touches the wall. Impulses are per unit of mass."""
        store = self._store
        d = store.dimensions
        radii = store.type_properties[EntityType.BALL]["radius"][hit]
        rotating = store.enable_rotation[hit]
        arm = np.zeros((len(hit), d), dtype=np.float64)
        arm[:, axis] = side * radii

        slip = store.velocities[hit]
        slip[rotating] += omega_cross_r(
            store.angular_velocities[hit[rotating]], arm[rotating], d
        )
        slip[:, axis] = 0.0
        speed = np.linalg.norm(slip, axis=1)

        # What stops the slip: part of it goes into the spin of a solid ball (2/5 m r^2)
        stopping = np.where(rotating, speed / 3.5, speed)
        friction = np.minimum(stopping, store.friction_coeffs[hit] * impulses)
        change = -(friction / np.maximum(speed, EPS))[:, None] * slip
        store.velocities[hit] += change

        spin = r_cross_j(arm[rotating], change[rotating], d)
        inertia = 0.4 * radii[rotating] ** 2
        store.angular_velocities[hit[rotating]] += (
            spin / inertia if d == 2 else spin / inertia[:, None]
        )
