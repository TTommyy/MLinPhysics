"""Convert between engine state and ``SceneData``."""

import uuid
from collections.abc import Iterable
from datetime import datetime

import numpy as np

from physics_sim.core import Entity, Force
from physics_sim.entities import Ball, CircleObstacle, RectangleObstacle
from physics_sim.scene.forces import force_from_record, force_to_record
from physics_sim.scene.model import ImportReport, SceneData
from physics_sim.ui.utils import sanitize_color

from .data_export_mixin import TYPE_NAMES, to_python
from .types import EntityType

_GROUP_TYPES = {
    "ball": EntityType.BALL,
    "rect": EntityType.RECTANGLE_OBSTACLE,
    "circle": EntityType.CIRCLE_OBSTACLE,
}


class SceneIOMixin:
    # ------------------------------------------------------------------ export
    def export_scene(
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
            dimensions=self._dimensions,
            bounds=tuple(float(b) for b in self.bounds),
            sim_time=float(sim_time),
            friction_enabled=bool(self.friction_enabled),
            saved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            author=author.strip(),
            order=[self._entity_ids[i] for i in indices],
            groups=self._scene_groups(indices),
            forces=[force_to_record(f) for f in self._scene_forces(forces)],
        )

    def _scene_indices(self, entity_ids: Iterable[str] | None) -> np.ndarray:
        if entity_ids is None:
            return np.arange(self._n_entities)
        indices = []
        for entity_id in set(entity_ids):
            if entity_id not in self._id_to_index:
                raise ValueError(f"Unknown entity id: {entity_id!r}")
            indices.append(self._id_to_index[entity_id])
        return np.array(sorted(indices), dtype=np.int64)

    def _scene_forces(self, forces: Iterable[Force] | None) -> list[Force]:
        if forces is None:
            return list(self.forces)
        wanted = {id(f): f for f in forces}
        active = {id(f) for f in self.forces}
        for key, force in wanted.items():
            if key not in active:
                raise ValueError(f"Force isn't active in this engine: {force!r}")
        return [f for f in self.forces if id(f) in wanted]

    def _scene_groups(self, indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        groups: dict[str, dict[str, np.ndarray]] = {}
        for group, etype in _GROUP_TYPES.items():
            rows = indices[self._entity_types[indices] == etype]
            if rows.size == 0:
                continue
            props = self._type_properties[etype]
            columns: dict[str, np.ndarray] = {
                "id": np.array([self._entity_ids[i] for i in rows], dtype=np.str_),
                "position": self._positions[rows].copy(),
                "friction": self._friction_coeffs[rows].copy(),
                "color": np.array(
                    [sanitize_color(props["color"][i]) for i in rows], dtype=np.uint8
                ),
            }
            if group == "ball":
                columns.update(
                    velocity=self._velocities[rows].copy(),
                    radius=props["radius"][rows].copy(),
                    mass=self._masses[rows].copy(),
                    restitution=self._restitutions[rows].copy(),
                    drag=self._drag_coeffs[rows].copy(),
                    rotation_enabled=self._enable_rotation[rows].copy(),
                    angular_velocity=self._angular_velocities[rows].copy(),
                    orientation=self._orientations[rows].copy(),
                )
            elif group == "rect":
                columns.update(
                    width=props["width"][rows].copy(),
                    height=props["height"][rows].copy(),
                )
                if self._dimensions == 3:
                    columns["depth"] = np.array(
                        [props["depth"][i] for i in rows], dtype=np.float64
                    )
            else:
                columns["radius"] = props["radius"][rows].copy()
            groups[group] = columns
        return groups

    def get_scene_inventory_data(self) -> list[dict]:
        """Every entity, including obstacles, in engine order."""
        n = self._n_entities
        balls = self._type_properties[EntityType.BALL]
        types = self._entity_types[:n].tolist()
        positions = to_python(self._positions[:n])
        velocities = to_python(self._velocities[:n])
        masses = self._masses[:n].tolist()
        ball_radii = balls["radius"][:n].tolist()

        data: list[dict] = []
        for i, etype in enumerate(types):
            entry: dict = {
                "id": self._entity_ids[i],
                "type": TYPE_NAMES[etype],
                "position": positions[i],
            }
            if etype == EntityType.BALL:
                entry["mass"] = masses[i]
                entry["radius"] = ball_radii[i]
                entry["velocity"] = velocities[i]
            elif etype == EntityType.RECTANGLE_OBSTACLE:
                props = self._type_properties[EntityType.RECTANGLE_OBSTACLE]
                entry["width"] = float(props["width"][i])
                entry["height"] = float(props["height"][i])
                if self._dimensions == 3:
                    entry["depth"] = float(props["depth"][i])
            else:
                props = self._type_properties[EntityType.CIRCLE_OBSTACLE]
                entry["radius"] = float(props["radius"][i])
            data.append(entry)
        return data

    # ------------------------------------------------------------------ import
    def import_scene(self, scene: SceneData, mode: str) -> ImportReport:
        """Load ``scene``. Everything is validated before the engine changes."""
        if mode == "replace":
            return self._import_replace(scene)
        if mode == "merge":
            return self._import_merge(scene)
        raise ValueError(f"Unsupported import mode: {mode!r}")

    def _import_replace(self, scene: SceneData) -> ImportReport:
        if tuple(scene.bounds) != tuple(self.bounds):
            raise ValueError(
                f"Scene bounds {scene.bounds} don't match engine bounds {self.bounds}"
            )
        entities = self._build_scene_entities(scene)
        forces = [force_from_record(r, self._dimensions) for r in scene.forces]
        self.clear()
        self.clear_forces()
        for entity in entities:
            self.add_entity(entity)
        for force in forces:
            self.add_force(force)
        return ImportReport(
            added=len(entities), forces_added=[type(f).get_name() for f in forces]
        )

    def _import_merge(self, scene: SceneData) -> ImportReport:
        if scene.dimensions != self._dimensions:
            raise ValueError(
                f"Can't merge a {scene.dimensions}D scene into a "
                f"{self._dimensions}D scene"
            )
        report = ImportReport()
        entities = self._build_scene_entities(scene)
        forces = [force_from_record(r, self._dimensions) for r in scene.forces]

        kept = [e for e in entities if self._is_in_bounds(e.position)]
        report.skipped_out_of_bounds = len(entities) - len(kept)
        taken = set(self._id_to_index) | {e.id for e in kept}
        used: set[str] = set()
        for entity in kept:
            if entity.id in self._id_to_index or entity.id in used:
                entity.id = _new_entity_id(taken)
                taken.add(entity.id)
                report.ids_reassigned += 1
            used.add(entity.id)

        for entity in kept:
            self.add_entity(entity)
        report.added = len(kept)

        for force in forces:
            name = type(force).get_name()
            slot = next(
                (
                    i
                    for i, active in enumerate(self.forces)
                    if type(active) is type(force)
                ),
                None,
            )
            if force.is_unique() and slot is not None:
                self.forces[slot] = force
                report.forces_replaced.append(name)
            else:
                self.add_force(force)
                report.forces_added.append(name)
        return report

    def _is_in_bounds(self, position: np.ndarray) -> bool:
        return all(
            0.0 <= float(position[k]) <= float(self.bounds[k])
            for k in range(self._dimensions)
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
            self._validate_entity_for_engine(entity)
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


def _build_rect(columns, row: int, entity_id: str, dimensions: int) -> RectangleObstacle:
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
