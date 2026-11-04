import numpy as np

from .types import EntityType


class BoundaryMixin:
    def _handle_boundary_collisions_vectorized(self) -> None:
        n = self._n_entities
        ball_mask = self._dynamic_mask[:n] & (self._entity_types[:n] == EntityType.BALL)
        ball_indices = np.where(ball_mask)[0]
        if len(ball_indices) == 0:
            return

        radii = self._type_properties[EntityType.BALL]["radius"][ball_indices]

        for axis, bound in enumerate(self.bounds):
            low_collision = self._positions[ball_indices, axis] - radii < 0.0
            if low_collision.any():
                hit = ball_indices[low_collision]
                self._positions[hit, axis] = radii[low_collision]
                self._velocities[hit, axis] *= -self._restitutions[hit]

            high_collision = self._positions[ball_indices, axis] + radii > bound
            if high_collision.any():
                hit = ball_indices[high_collision]
                self._positions[hit, axis] = bound - radii[high_collision]
                self._velocities[hit, axis] *= -self._restitutions[hit]
