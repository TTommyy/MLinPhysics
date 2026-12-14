from collections.abc import Iterable
from typing import Any

import numpy as np

from physics_sim.core import BallStates, Entity, Force, ImportReport, PhysicsEngine, SceneData
from physics_sim.core.validation import is_bool_like

from .boundaries import Boundaries
from .broadphase import Broadphase
from .collision_solver import CollisionSolver
from .constraints import Constraints
from .data_export import DataExport
from .energy import Energy
from .entity_store import EntityStore
from .force_system import ForceSystem
from .integrator import Integrator
from .scene_io import SceneIO
from .types import ENTITY_CLASS_TO_TYPE


class NumpyPhysicsEngine(PhysicsEngine):
    """Creates the parts of the engine and decides what each one does when."""

    def __init__(
        self,
        bounds: tuple[float, ...],
        friction_enabled: bool = True,
        wall_friction: bool = True,
    ):
        super().__init__(bounds, friction_enabled, wall_friction)
        self._paused: bool = False
        self._store = EntityStore(self.dimensions)
        self._force_system = ForceSystem(self._store)
        self._integrator = Integrator(self._store)
        self._constraints = Constraints(self._store)
        self._boundaries = Boundaries(self._store)
        self._broadphase = Broadphase(self._store)
        self._collisions = CollisionSolver(self._store)
        self._energy = Energy(self._store)
        self._export = DataExport(self._store, self._force_system)
        self._scene_io = SceneIO(self, self._store)

    # ------------------------------------------------------------------ running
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

        # Also without entities, so that a force that doesn't fit is noticed at once
        self._force_system.validate(self.forces)

        store = self._store
        dyn = store.dynamic_mask[: store.count]
        if self._paused or not dyn.any():
            return

        previous = store.positions[: store.count][dyn]
        self._integrator.reset_accelerations(dyn)
        self._force_system.apply(self.forces, dt_val, dyn)
        self._integrator.move(dt_val, dyn)
        self._constraints.apply(self.forces, previous, dt_val, dyn)

        self._boundaries.resolve(
            self.bounds, self.friction_enabled and self.wall_friction
        )
        pairs = self._broadphase.find_pairs(self.bounds)
        self._collisions.resolve(pairs, self.friction_enabled)

    def pause(self) -> None:
        self._paused = True

    def is_paused(self) -> bool:
        return self._paused

    def toggle_pause(self) -> None:
        self._paused = not self._paused

    # ------------------------------------------------------------------ entities
    def add_entity(self, entity: Entity) -> None:
        self._store.add(entity)

    def remove_entity(self, entity_id: str) -> None:
        self._store.remove(entity_id)

    def clear(self) -> None:
        self._store.clear()
        self._force_system.clear()

    def get_supported_entity_types(self) -> list[type]:
        return list(ENTITY_CLASS_TO_TYPE)

    def get_entity_for_editing(self, entity_id: str) -> Entity | None:
        return self._store.get(entity_id)

    def update_entity_from_object(self, entity: Entity) -> bool:
        return self._store.update(entity)

    # ------------------------------------------------------------------ reading
    def get_render_data(self) -> list[dict]:
        return self._export.render_data()

    def get_ball_states(self) -> BallStates:
        return self._export.ball_states()

    def get_inventory_data(self) -> list[dict]:
        return self._export.inventory()

    def get_scene_inventory_data(self) -> list[dict]:
        return self._export.scene_inventory()

    def get_entity_counts_by_type(self) -> dict[str, int]:
        return self._export.counts_by_type()

    def get_energies(self) -> dict[str, float]:
        return self._energy.total(self.forces)

    def get_forces_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        return self._force_system.sample(self.forces, sample_points)

    # ------------------------------------------------------------------ scenes
    def export_scene(
        self,
        *,
        entity_ids: Iterable[str] | None = None,
        forces: Iterable[Force] | None = None,
        kind: str = "full",
        sim_time: float = 0.0,
        author: str = "",
    ) -> SceneData:
        return self._scene_io.export(
            entity_ids=entity_ids,
            forces=forces,
            kind=kind,
            sim_time=sim_time,
            author=author,
        )

    def import_scene(self, scene: SceneData, mode: str) -> ImportReport:
        return self._scene_io.load(scene, mode)
