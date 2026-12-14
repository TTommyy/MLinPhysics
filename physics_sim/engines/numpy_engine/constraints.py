import numpy as np

from physics_sim.core import Force

from .entity_store import EntityStore


class Constraints:
    """Moves entities to where springs, wires and the like allow (PBD)."""

    def __init__(self, store: EntityStore):
        self._store = store

    def apply(
        self, forces: list[Force], previous: np.ndarray, dt: float, dyn: np.ndarray
    ) -> None:
        """``previous`` is where the dynamic entities were before this step."""
        store = self._store
        n = len(dyn)
        d = store.dimensions
        n_dyn = int(np.sum(dyn))
        for force in forces:
            positions_new = force.apply_constraints(
                positions=store.positions[:n][dyn],
                velocities=store.velocities[:n][dyn],
                masses=store.masses[:n][dyn],
                entity_types=store.entity_types[:n][dyn],
                dt=dt,
            )

            if positions_new is not None:
                if not isinstance(positions_new, np.ndarray) or positions_new.shape != (
                    n_dyn,
                    d,
                ):
                    raise ValueError(
                        f"Constraint {force.name} returned invalid shape "
                        f"{getattr(positions_new, 'shape', None)}, expected {(n_dyn, d)}"
                    )
                store.positions[:n][dyn] = positions_new

        store.velocities[:n][dyn] = (store.positions[:n][dyn] - previous) / dt
