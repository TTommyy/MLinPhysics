"""Convert between engine state and ``SceneData``."""

import uuid
from collections.abc import Iterable
from datetime import datetime

import numpy as np

from physics_sim.core import Entity, Force, ImportReport, PhysicsEngine, SceneData
from physics_sim.core.color import sanitize_color
from physics_sim.entities import Ball, CircleObstacle, RectangleObstacle
from physics_sim.scene.forces import force_from_record, force_to_record

from .entity_store import EntityStore
from .entity_validation import validate_entity
from .types import EntityType

_GROUP_TYPES = {
    "ball": EntityType.BALL,
    "rect": EntityType.RECTANGLE_OBSTACLE,
    "circle": EntityType.CIRCLE_OBSTACLE,
}


class SceneIO:
    """Saves the engine as ``SceneData`` and loads it again."""

    def __init__(self, engine: PhysicsEngine, store: EntityStore):
        self._engine = engine
        self._store = store

    # ------------------------------------------------------------------ export
    def export(
        self,
        *,
        entity_ids: Iterable[str] | None = None,
        forces: Iterable[Force] | None = None,
        kind: str = "full",
        sim_time: float = 0.0,
        author: str = "",
    ) -> SceneData:
        """Snapshot entities and forces. ``None`` means all of them."""
        indices = self._scene_indices(entity_ids)
        return SceneData(
            kind=kind,
            dimensions=self._store.dimensions,
            bounds=tuple(float(b) for b in self._engine.bounds),
            sim_time=float(sim_time),
            friction_enabled=bool(self._engine.friction_enabled),
            saved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            author=author.strip(),
            order=[self._store.ids[i] for i in indices],
            groups=self._scene_groups(indices),
            forces=[force_to_record(f) for f in self._scene_forces(forces)],
        )

    def _scene_indices(self, entity_ids: Iterable[str] | None) -> np.ndarray:
        if entity_ids is None:
            return np.arange(self._store.count)
        indices = []
        for entity_id in set(entity_ids):
            row = self._store.row_of(entity_id)
            if row is None:
                raise ValueError(f"Unknown entity id: {entity_id!r}")
            indices.append(row)
        return np.array(sorted(indices), dtype=np.int64)

    def _scene_forces(self, forces: Iterable[Force] | None) -> list[Force]:
        if forces is None:
            return list(self._engine.forces)
        wanted = {id(f): f for f in forces}
        active = {id(f) for f in self._engine.forces}
        for key, force in wanted.items():
            if key not in active:
                raise ValueError(f"Force isn't active in this engine: {force!r}")
        return [f for f in self._engine.forces if id(f) in wanted]

    def _scene_groups(self, indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        store = self._store
        groups: dict[str, dict[str, np.ndarray]] = {}
        for group, etype in _GROUP_TYPES.items():
            rows = indices[store.entity_types[indices] == etype]
            if rows.size == 0:
                continue
            props = store.type_properties[etype]
            columns: dict[str, np.ndarray] = {
                "id": np.array([store.ids[i] for i in rows], dtype=np.str_),
                "position": store.positions[rows].copy(),
                "friction": store.friction_coeffs[rows].copy(),
                "color": np.array(
                    [sanitize_color(props["color"][i]) for i in rows], dtype=np.uint8
                ),
            }
            if group == "ball":
                columns.update(
                    velocity=store.velocities[rows].copy(),
                    radius=props["radius"][rows].copy(),
                    mass=store.masses[rows].copy(),
                    restitution=store.restitutions[rows].copy(),
                    drag=store.drag_coeffs[rows].copy(),
                    rotation_enabled=store.enable_rotation[rows].copy(),
                    angular_velocity=store.angular_velocities[rows].copy(),
                    orientation=store.orientations[rows].copy(),
                )
            elif group == "rect":
                columns.update(
                    width=props["width"][rows].copy(),
                    height=props["height"][rows].copy(),
                )
                if store.dimensions == 3:
                    columns["depth"] = np.array(
                        [props["depth"][i] for i in rows], dtype=np.float64
                    )
            else:
                columns["radius"] = props["radius"][rows].copy()
            groups[group] = columns
        return groups

    # ------------------------------------------------------------------ import
    def load(self, scene: SceneData, mode: str) -> ImportReport:
        """Load ``scene``. Everything is validated before the engine changes."""
        if mode == "replace":
            return self._replace(scene)
        if mode == "merge":
            return self._merge(scene)
        raise ValueError(f"Unsupported import mode: {mode!r}")

    def _replace(self, scene: SceneData) -> ImportReport:
        if tuple(scene.bounds) != tuple(self._engine.bounds):
            raise ValueError(
                f"Scene bounds {scene.bounds} don't match engine bounds {self._engine.bounds}"
            )
        entities = self._build_scene_entities(scene)
        forces = [force_from_record(r, self._store.dimensions) for r in scene.forces]
        self._engine.clear()
        self._engine.clear_forces()
        for entity in entities:
            self._engine.add_entity(entity)
        for force in forces:
            self._engine.add_force(force)
        return ImportReport(
            added=len(entities), forces_added=[type(f).get_name() for f in forces]
        )

    def _merge(self, scene: SceneData) -> ImportReport:
        store = self._store
        if scene.dimensions != store.dimensions:
            raise ValueError(
                f"Can't merge a {scene.dimensions}D scene into a "
                f"{store.dimensions}D scene"
            )
        report = ImportReport()
        entities = self._build_scene_entities(scene)
        forces = [force_from_record(r, store.dimensions) for r in scene.forces]

        kept = [e for e in entities if self._is_in_bounds(e.position)]
        report.skipped_ids = [e.id for e in entities if not self._is_in_bounds(e.position)]
        report.skipped_out_of_bounds = len(report.skipped_ids)
        taken = set(store.ids[: store.count]) | {e.id for e in kept}
        used: set[str] = set()
        for entity in kept:
            if store.row_of(entity.id) is not None or entity.id in used:
                new_id = _new_entity_id(taken)
                report.new_ids[entity.id] = new_id
                entity.id = new_id
                taken.add(new_id)
                report.ids_reassigned += 1
            used.add(entity.id)

        for entity in kept:
            self._engine.add_entity(entity)
        report.added = len(kept)

        for force in forces:
            name = type(force).get_name()
            active = next(
                (f for f in self._engine.forces if type(f) is type(force)), None
            )
            if force.is_unique() and active is not None:
                self._engine.replace_force(active, force)
                report.forces_replaced.append(name)
            else:
                self._engine.add_force(force)
                report.forces_added.append(name)
        return report

    def _is_in_bounds(self, position: np.ndarray) -> bool:
        return all(
            0.0 <= float(position[k]) <= float(self._engine.bounds[k])
            for k in range(self._store.dimensions)
        )

    def _build_scene_entities(self, scene: SceneData) -> list[Entity]:
        if len(set(scene.order)) != len(scene.order):
            raise ValueError("Scene has duplicate entity ids")
        rows: dict[str, tuple[str, int]] = {}
        for group, columns in scene.groups.items():
            for row, entity_id in enumerate(columns["id"].tolist()):
                rows[entity_id] = (group, row)
        entities: list[Entity] = []
        for entity_id in scene.order:
            group, row = rows[entity_id]
            entity = _BUILDERS[group](
                scene.groups[group], row, entity_id, scene.dimensions
            )
            validate_entity(entity, self._store.dimensions)
            entities.append(entity)
        return entities


def _new_entity_id(taken: set[str]) -> str:
    while True:
        candidate = uuid.uuid4().hex[:8]
        if candidate not in taken:
            return candidate


def _color(columns: dict[str, np.ndarray], row: int) -> tuple[int, ...]:
    return tuple(int(c) for c in columns["color"][row])


def _build_ball(columns, row: int, entity_id: str, dimensions: int) -> Ball:
    angular = columns["angular_velocity"][row]
    orientation = columns["orientation"][row]
    return Ball(
        position=columns["position"][row].copy(),
        velocity=columns["velocity"][row].copy(),
        radius=float(columns["radius"][row]),
        mass=float(columns["mass"][row]),
        color=_color(columns, row),
        restitution=float(columns["restitution"][row]),
        drag_coefficient=float(columns["drag"][row]),
        friction_coefficient=float(columns["friction"][row]),
        enable_rotation=bool(columns["rotation_enabled"][row]),
        angular_velocity=angular.copy() if dimensions == 3 else float(angular),
        orientation=orientation.copy() if dimensions == 3 else float(orientation),
        entity_id=entity_id,
    )


def _build_rect(
    columns, row: int, entity_id: str, dimensions: int
) -> RectangleObstacle:
    return RectangleObstacle(
        position=columns["position"][row].copy(),
        width=float(columns["width"][row]),
        height=float(columns["height"][row]),
        depth=float(columns["depth"][row]) if dimensions == 3 else None,
        color=_color(columns, row),
        friction_coefficient=float(columns["friction"][row]),
        entity_id=entity_id,
    )


def _build_circle(columns, row: int, entity_id: str, dimensions: int) -> CircleObstacle:
    return CircleObstacle(
        position=columns["position"][row].copy(),
        radius=float(columns["radius"][row]),
        color=_color(columns, row),
        friction_coefficient=float(columns["friction"][row]),
        entity_id=entity_id,
    )


_BUILDERS = {"ball": _build_ball, "rect": _build_rect, "circle": _build_circle}
