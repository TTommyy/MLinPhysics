from __future__ import annotations

import numpy as np

from physics_sim.core import Force

from .entity_store import EntityStore
from .types import EntityType


class Energy:
    """Kinetic and potential energy of the moving entities."""

    def __init__(self, store: EntityStore):
        self._store = store

    def total(self, forces: list[Force]) -> dict[str, float]:
        store = self._store
        if store.count == 0:
            return {"kinetic": 0.0, "potential": 0.0, "total": 0.0}
        n = store.count
        dyn = store.dynamic_mask[:n]
        if not np.any(dyn):
            return {"kinetic": 0.0, "potential": 0.0, "total": 0.0}

        velocities_sq = np.sum(store.velocities[:n][dyn] ** 2, axis=1)
        kinetic = float(0.5 * np.sum(store.masses[:n][dyn] * velocities_sq))

        rot_mask = (
            dyn
            & (store.entity_types[:n] == EntityType.BALL)
            & store.enable_rotation[:n]
        )
        if np.any(rot_mask):
            rot_idx = np.where(rot_mask)[0]
            radii = store.type_properties[EntityType.BALL]["radius"][rot_idx]
            inertia = 0.4 * store.masses[rot_idx] * (radii**2)
            omega = store.angular_velocities[rot_idx]
            omega_sq = omega**2 if omega.ndim == 1 else np.sum(omega**2, axis=1)
            kinetic += float(0.5 * np.sum(inertia * omega_sq))

        potential = float(
            sum(
                force.get_potential_energy_contribution(
                    positions=store.positions[:n][dyn],
                    masses=store.masses[:n][dyn],
                )
                for force in forces
            )
        )
        total = kinetic + potential
        return {"kinetic": kinetic, "potential": potential, "total": total}
