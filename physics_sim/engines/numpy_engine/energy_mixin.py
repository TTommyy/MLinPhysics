from __future__ import annotations

from typing import Protocol

import numpy as np

from physics_sim.core import Force

from .types import EntityType


class EnergyAttrs(Protocol):
    forces: list[Force]
    _n_entities: int
    _positions: np.ndarray
    _velocities: np.ndarray
    _masses: np.ndarray
    _dynamic_mask: np.ndarray
    _entity_types: np.ndarray
    _enable_rotation: np.ndarray
    _angular_velocities: np.ndarray
    _type_properties: dict


class EnergyMixin(EnergyAttrs):
    def get_energies(self) -> dict[str, float]:
        if self._n_entities == 0:
            return {"kinetic": 0.0, "potential": 0.0, "total": 0.0}
        n = self._n_entities
        dyn = self._dynamic_mask[:n]
        if not np.any(dyn):
            return {"kinetic": 0.0, "potential": 0.0, "total": 0.0}

        velocities_sq = np.sum(self._velocities[:n][dyn] ** 2, axis=1)
        kinetic = float(0.5 * np.sum(self._masses[:n][dyn] * velocities_sq))

        rot_mask = (
            dyn
            & (self._entity_types[:n] == EntityType.BALL)
            & self._enable_rotation[:n]
        )
        if np.any(rot_mask):
            rot_idx = np.where(rot_mask)[0]
            radii = self._type_properties[EntityType.BALL]["radius"][rot_idx]
            inertia = 0.4 * self._masses[rot_idx] * (radii**2)
            omega = self._angular_velocities[rot_idx]
            omega_sq = omega**2 if omega.ndim == 1 else np.sum(omega**2, axis=1)
            kinetic += float(0.5 * np.sum(inertia * omega_sq))

        potential = float(
            sum(
                force.get_potential_energy_contribution(
                    positions=self._positions[:n][dyn],
                    masses=self._masses[:n][dyn],
                )
                for force in self.forces
            )
        )
        total = kinetic + potential
        return {"kinetic": kinetic, "potential": potential, "total": total}
