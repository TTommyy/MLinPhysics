import numpy as np

from .entity_store import EntityStore
from .types import EntityType


class Boundaries:
    """Keeps balls inside the walls."""

    def __init__(self, store: EntityStore):
        self._store = store

    def resolve(self, bounds: tuple[float, ...]) -> None:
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
                store.velocities[hit, axis] *= -store.restitutions[hit]

            high_collision = store.positions[ball_indices, axis] + radii > bound
            if high_collision.any():
                hit = ball_indices[high_collision]
                store.positions[hit, axis] = bound - radii[high_collision]
                store.velocities[hit, axis] *= -store.restitutions[hit]
