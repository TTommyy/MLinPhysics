from __future__ import annotations

from typing import Any

import numpy as np

from physics_sim.core import Force

from .columns import to_python
from .entity_store import EntityStore


class ForceSystem:
    """Applies forces, and remembers those of the last step."""

    def __init__(self, store: EntityStore):
        self._store = store
        # (name, vectors), with one row per dynamic entity of the last step.
        # The store's ``force_rows`` has each entity's row.
        self._applied: list[tuple[str, np.ndarray]] = []

    def clear(self) -> None:
        """Forget the forces of the last step."""
        self._applied = []

    def validate(self, forces: list[Force]) -> None:
        d = self._store.dimensions
        empty_pos = np.zeros((0, d), dtype=np.float64)
        empty_vel = np.zeros((0, d), dtype=np.float64)
        empty_mass = np.zeros((0,), dtype=np.float64)
        empty_types = np.zeros((0,), dtype=np.int32)

        for force in forces:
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

    def apply(self, forces: list[Force], dt: float, dyn: np.ndarray) -> None:
        store = self._store
        n = len(dyn)
        d = store.dimensions
        pos_dyn = store.positions[:n][dyn]
        vel_dyn = store.velocities[:n][dyn]
        mass_dyn = store.masses[:n][dyn]
        drag_dyn = store.drag_coeffs[:n][dyn]
        cs_dyn = store.cross_sections[:n][dyn]
        et_dyn = store.entity_types[:n][dyn]
        n_dyn = pos_dyn.shape[0]

        self._applied = []
        store.force_rows[:n] = -1
        store.force_rows[:n][dyn] = np.arange(n_dyn)

        for force in forces:
            force_vectors = force.apply_force(
                positions=pos_dyn,
                velocities=vel_dyn,
                masses=mass_dyn,
                drag_coeffs=drag_dyn,
                cross_sections=cs_dyn,
                entity_types=et_dyn,
                dt=dt,
            )
            if not isinstance(force_vectors, np.ndarray) or force_vectors.shape != (
                n_dyn,
                d,
            ):
                raise ValueError(
                    f"Force {force.name} returned invalid shape "
                    f"{getattr(force_vectors, 'shape', None)}, expected {(n_dyn, d)}"
                )
            masses_reshaped = mass_dyn[:, np.newaxis]
            store.accelerations[:n][dyn] += force_vectors / masses_reshaped
            self._applied.append((force.name, force_vectors))

    def applied_to(self, rows: np.ndarray) -> list[list[dict]]:
        """Forces of the last step on each of the given entities."""
        forces: list[list[dict]] = [[] for _ in rows]
        force_rows = self._store.force_rows[rows]
        # Entities added since the last step have no forces yet
        has_forces = np.flatnonzero(force_rows >= 0)
        for name, all_vectors in self._applied:
            vectors = all_vectors[force_rows[has_forces]]
            for i, vector, magnitude in zip(
                has_forces.tolist(),
                to_python(vectors),
                np.linalg.norm(vectors, axis=1).tolist(),
            ):
                forces[i].append(
                    {"name": name, "vector": vector, "magnitude": magnitude}
                )
        return forces

    def sample(self, forces: list[Force], sample_points: np.ndarray) -> dict[str, Any]:
        """What the forces would do to a resting 1 kg entity at each point."""
        d = self._store.dimensions
        # Validate force dimensions before anything else
        self.validate(forces)

        if sample_points is None:
            return {
                "vector_field": np.zeros((0, d), dtype=np.float64),
                "overlays": [],
            }

        raw = np.asarray(sample_points)
        if raw.dtype == bool:
            raise ValueError("sample_points cannot be boolean")

        if raw.ndim == 1 and raw.size == 0:
            positions = np.zeros((0, d), dtype=np.float64)
        else:
            if raw.ndim != 2 or raw.shape[1] != d:
                raise ValueError(
                    f"sample_points must have shape (N, {d}), got {raw.shape}"
                )
            positions = np.asarray(raw, dtype=np.float64)
            if not np.all(np.isfinite(positions)):
                raise ValueError("sample_points must contain only finite values")

        if len(positions) == 0:
            return {
                "vector_field": np.zeros((0, d), dtype=np.float64),
                "overlays": [],
            }

        velocities = np.zeros_like(positions)
        masses = np.ones((len(positions),), dtype=np.float64)
        entity_types = np.zeros((len(positions),), dtype=np.int32)
        dt = 0.0

        accumulated = np.zeros_like(positions, dtype=np.float64)
        overlays: list[dict[str, Any]] = []

        for force in forces:
            vecs = force.apply_force(
                positions=positions,
                velocities=velocities,
                masses=masses,
                entity_types=entity_types,
                dt=dt,
            )
            if not isinstance(vecs, np.ndarray) or vecs.shape != accumulated.shape:
                raise ValueError(
                    f"Force {force.name} returned shape "
                    f"{getattr(vecs, 'shape', None)}, expected {accumulated.shape}"
                )
            accumulated += vecs

            rd = force.get_render_data(np.empty((0, d), dtype=np.float64))
            if isinstance(rd, dict):
                ov = rd.get("overlays")
                if isinstance(ov, list):
                    overlays.extend(ov)

        return {"vector_field": accumulated, "overlays": overlays}
