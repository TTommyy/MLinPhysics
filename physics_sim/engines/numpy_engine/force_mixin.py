from __future__ import annotations

from typing import Protocol

import numpy as np

from physics_sim.core import Force


class ForceMixinAttrs(Protocol):
    _dimensions: int
    _applied_forces: list[list[tuple[str, np.ndarray]]]
    forces: list[Force]
    _positions: np.ndarray
    _velocities: np.ndarray
    _masses: np.ndarray
    _drag_coeffs: np.ndarray
    _cross_sections: np.ndarray
    _entity_types: np.ndarray
    _accelerations: np.ndarray


class ForceMixin(ForceMixinAttrs):
    def _validate_forces(self) -> None:
        d = self._dimensions
        empty_pos = np.zeros((0, d), dtype=np.float64)
        empty_vel = np.zeros((0, d), dtype=np.float64)
        empty_mass = np.zeros((0,), dtype=np.float64)
        empty_types = np.zeros((0,), dtype=np.int32)

        for force in self.forces:
            if not isinstance(force, Force):
                raise ValueError(f"Unsupported force object: {type(force)}")
            force.validate_for_dimensions(d)
            # Also probe custom Force subclasses at dt=0 with 0 entities to ensure
            # output dimensionality matches without mutating time state.
            probe = force.apply_force(
                positions=empty_pos,
                velocities=empty_vel,
                masses=empty_mass,
                drag_coeffs=empty_mass,
                cross_sections=empty_mass,
                entity_types=empty_types,
                dt=0.0,
            )
            if not isinstance(probe, np.ndarray) or probe.shape != (0, d):
                raise ValueError(
                    f"Force {force.name} returned shape {getattr(probe, 'shape', None)}, "
                    f"expected (0, {d})"
                )

    def _clear_applied_forces(self, n: int) -> None:
        for i in range(n):
            self._applied_forces[i].clear()

    def _apply_forces(self, dt: float, dyn: np.ndarray, n: int) -> None:
        d = self._dimensions
        pos_dyn = self._positions[:n][dyn]
        vel_dyn = self._velocities[:n][dyn]
        mass_dyn = self._masses[:n][dyn]
        drag_dyn = self._drag_coeffs[:n][dyn]
        cs_dyn = self._cross_sections[:n][dyn]
        et_dyn = self._entity_types[:n][dyn]
        n_dyn = pos_dyn.shape[0]

        for force in self.forces:
            force_vectors = force.apply_force(
                positions=pos_dyn,
                velocities=vel_dyn,
                masses=mass_dyn,
                drag_coeffs=drag_dyn,
                cross_sections=cs_dyn,
                entity_types=et_dyn,
                dt=dt,
            )
            if (
                not isinstance(force_vectors, np.ndarray)
                or force_vectors.shape != (n_dyn, d)
            ):
                raise ValueError(
                    f"Force {force.name} returned invalid shape "
                    f"{getattr(force_vectors, 'shape', None)}, expected {(n_dyn, d)}"
                )
            masses_reshaped = mass_dyn[:, np.newaxis]
            self._accelerations[:n][dyn] += force_vectors / masses_reshaped

            dyn_indices = np.where(dyn)[0]
            for i, entity_idx in enumerate(dyn_indices):
                self._applied_forces[entity_idx].append((force.name, force_vectors[i]))
