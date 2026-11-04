from typing import Protocol

import numpy as np

from physics_sim.core import Force


class PBDMixInAttr(Protocol):
    _dimensions: int
    forces: list[Force]
    _positions: np.ndarray
    _velocities: np.ndarray
    _masses: np.ndarray
    _entity_types: np.ndarray
    _prev_positions: np.ndarray


class PBDMixIn(PBDMixInAttr):
    def _apply_constraints(self, dt: float, dyn: np.ndarray, n: int) -> None:
        d = self._dimensions
        n_dyn = int(np.sum(dyn))
        for force in self.forces:
            positions_new = force.apply_constraints(
                positions=self._positions[:n][dyn],
                velocities=self._velocities[:n][dyn],
                masses=self._masses[:n][dyn],
                entity_types=self._entity_types[:n][dyn],
                dt=dt,
            )

            if positions_new is not None:
                if (
                    not isinstance(positions_new, np.ndarray)
                    or positions_new.shape != (n_dyn, d)
                ):
                    raise ValueError(
                        f"Constraint {force.name} returned invalid shape "
                        f"{getattr(positions_new, 'shape', None)}, expected {(n_dyn, d)}"
                    )
                self._positions[:n][dyn] = positions_new

        self._velocities[:n][dyn] = (
            self._positions[:n][dyn] - self._prev_positions
        ) / dt
