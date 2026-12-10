import logging
from typing import Any

import numpy as np

from physics_sim.core import PhysicsEngine
from physics_sim.core.validation import is_bool_like

from .boundary_mixin import BoundaryMixin
from .broadphase_mixin import BroadphaseMixin
from .collision_mixin import CollisionMixin
from .data_export_mixin import DataExportMixin
from .energy_mixin import EnergyMixin
from .entity_api_mixin import EntityApiMixin
from .force_mixin import ForceMixin
from .integration_mixin import IntegrationMixin
from .pbd_mixin import PBDMixIn
from .scene_io_mixin import SceneIOMixin
from .storage_mixin import StorageMixin

logger = logging.getLogger(__name__)


class NumpyPhysicsEngine(
    StorageMixin,
    ForceMixin,
    IntegrationMixin,
    PBDMixIn,
    BoundaryMixin,
    BroadphaseMixin,
    CollisionMixin,
    EntityApiMixin,
    DataExportMixin,
    EnergyMixin,
    SceneIOMixin,
    PhysicsEngine,
):
    def __init__(
        self,
        bounds: tuple[float, ...],
        bvh: bool = True,
        friction_enabled: bool = True,
    ):
        PhysicsEngine.__init__(
            self, bounds, friction_enabled=friction_enabled, bhv=bvh
        )
        StorageMixin.__init__(self)
        self._paused: bool = False
        self._bvh_enabled: bool = bool(bvh)
        self._handle_collisions = (
            self._handle_collisions_bvh if bvh else self._handle_collisions_vectorized
        )

    def add_force(self, force) -> None:
        if (
            hasattr(force, "_acceleration")
            and getattr(force, "_acceleration") is None
            and hasattr(force, "_resolved_dim")
        ):
            force._resolved_dim = self._dimensions
        super().add_force(force)

    def step(self, dt: float) -> None:
        """Advance simulation using vectorized Euler integration with PBD constraints."""
        if is_bool_like(dt):
            return
        try:
            dt_val = float(dt)
        except (TypeError, ValueError):
            return
        if not np.isfinite(dt_val) or dt_val <= 0.0:
            return

        # Validate active force dimensions on first step after mismatch
        self._validate_forces()

        if self._paused or self._n_entities == 0:
            return

        n = self._n_entities
        dyn = self._dynamic_mask[:n]
        if dyn.sum() == 0:
            return

        self._prev_positions = self._positions[:n][dyn].copy()

        self._reset_accelerations(dyn, n)
        self._clear_applied_forces(n)
        self._apply_forces(dt_val, dyn, n)
        self._integrate_euler(dt_val, dyn, n)
        self._apply_constraints(dt_val, dyn, n)

        self._handle_boundary_collisions_vectorized()
        self._handle_collisions()

    def _handle_collisions_bvh(self) -> None:
        pairs = self._build_bvh_and_pairs()
        self._resolve_with_pairs(pairs)

    def _handle_collisions_vectorized(self) -> None:
        pairs = self._build_non_bvh_pairs()
        self._resolve_with_pairs(pairs)

    def get_forces_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        d = self._dimensions
        # Validate force dimensions before anything else
        self._validate_forces()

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

        n = self._n_entities
        engine_state = {
            "all_positions": self._positions[:n].copy(),
            "all_velocities": self._velocities[:n].copy(),
            "all_masses": self._masses[:n].copy(),
            "entity_types": self._entity_types[:n].copy(),
            "type_properties": self._type_properties,
            "dynamic_mask": self._dynamic_mask[:n].copy(),
        }

        accumulated = np.zeros_like(positions, dtype=np.float64)
        overlays: list[dict[str, Any]] = []

        for force in self.forces:
            vecs = force.apply_force(
                positions=positions,
                velocities=velocities,
                masses=masses,
                entity_types=entity_types,
                dt=dt,
                engine_state=engine_state,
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
