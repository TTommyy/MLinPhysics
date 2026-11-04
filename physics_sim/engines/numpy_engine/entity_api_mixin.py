from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from physics_sim.core import Entity
from physics_sim.core.validation import (
    is_bool_like,
    validate_angular_value,
    validate_finite_scalar,
    validate_positive_finite,
    validate_vector,
)
from physics_sim.entities import (
    Ball,
    CircleObstacle,
    RectangleObstacle,
)

from .types import ENTITY_CLASS_TO_TYPE, EntityType


class EntityApiAttrs(Protocol):
    _dimensions: int
    _n_entities: int
    _capacity: int
    _entity_ids: list[str | None]
    _id_to_index: dict[str, int]
    _entity_types: np.ndarray
    _is_static: np.ndarray
    _dynamic_mask: np.ndarray
    _positions: np.ndarray
    _velocities: np.ndarray
    _accelerations: np.ndarray
    _masses: np.ndarray
    _restitutions: np.ndarray
    _drag_coeffs: np.ndarray
    _cross_sections: np.ndarray
    _friction_coeffs: np.ndarray
    _enable_rotation: np.ndarray
    _angular_velocities: np.ndarray
    _orientations: np.ndarray
    _type_properties: dict[EntityType, dict[str, np.ndarray | list]]
    _applied_forces: list[list[tuple[str, np.ndarray]]]

    def _grow_arrays(self) -> None: ...


class EntityApiMixin(EntityApiAttrs):
    def _validate_entity_for_engine(
        self, entity: Entity
    ) -> tuple[EntityType, dict[str, object]]:
        if entity is None:
            raise ValueError("Entity must not be None")
        etype = ENTITY_CLASS_TO_TYPE.get(type(entity))
        if etype is None:
            raise ValueError(f"Unsupported entity type: {type(entity)}")

        d = self._dimensions
        pos = validate_vector(
            getattr(entity, "position", None), expected_dims=(d,), name="position"
        )

        if etype == EntityType.BALL:
            assert isinstance(entity, Ball)
            vel = validate_vector(
                entity.velocity, expected_dims=(d,), name="velocity"
            )
            rad = validate_positive_finite(entity.radius, name="radius")
            mass = validate_positive_finite(entity.mass, name="mass")
            rest = validate_finite_scalar(entity.restitution, name="restitution")
            drag = validate_finite_scalar(
                entity.drag_coefficient, name="drag_coefficient"
            )
            fric = validate_finite_scalar(
                entity.friction_coefficient, name="friction_coefficient"
            )
            if not is_bool_like(entity.enable_rotation):
                raise ValueError(
                    f"enable_rotation must be a bool, got {entity.enable_rotation!r}"
                )
            ang_vel = validate_angular_value(
                entity.angular_velocity, dimensions=d, name="angular_velocity"
            )
            orient = validate_angular_value(
                entity.orientation, dimensions=d, name="orientation"
            )
            return etype, {
                "position": pos,
                "velocity": vel,
                "radius": rad,
                "mass": mass,
                "restitution": rest,
                "drag_coefficient": drag,
                "cross_sectional_area": math.pi * (rad**2),
                "friction_coefficient": fric,
                "color": entity.color,
                "enable_rotation": bool(entity.enable_rotation),
                "angular_velocity": ang_vel,
                "orientation": orient,
            }

        if etype == EntityType.RECTANGLE_OBSTACLE:
            assert isinstance(entity, RectangleObstacle)
            width = validate_positive_finite(entity.width, name="width")
            height = validate_positive_finite(entity.height, name="height")
            fric = validate_finite_scalar(
                entity.friction_coefficient, name="friction_coefficient"
            )
            raw_depth = getattr(entity, "depth", None)
            if d == 2:
                if raw_depth is not None:
                    raise ValueError("2D RectangleObstacle cannot have depth")
                depth_val: float | None = None
            else:
                depth_val = validate_positive_finite(raw_depth, name="depth")
            return etype, {
                "position": pos,
                "width": width,
                "height": height,
                "depth": depth_val,
                "friction_coefficient": fric,
                "color": entity.color,
            }

        assert isinstance(entity, CircleObstacle)
        rad = validate_positive_finite(entity.radius, name="radius")
        fric = validate_finite_scalar(
            entity.friction_coefficient, name="friction_coefficient"
        )
        return etype, {
            "position": pos,
            "radius": rad,
            "friction_coefficient": fric,
            "color": entity.color,
        }

    def add_entity(self, entity: Entity) -> None:
        etype, validated = self._validate_entity_for_engine(entity)
        entity_id = getattr(entity, "id", None)
        if not isinstance(entity_id, str) or not entity_id:
            raise ValueError(f"Invalid entity id: {entity_id!r}")
        if entity_id in self._id_to_index:
            raise ValueError(f"Duplicate entity id: {entity_id!r}")

        if self._n_entities >= self._capacity:
            self._grow_arrays()

        idx = self._n_entities
        self._write_validated_entity(etype, validated, idx)
        self._accelerations[idx] = 0.0
        self._applied_forces[idx].clear()
        self._entity_ids[idx] = entity_id
        self._id_to_index[entity_id] = idx
        self._n_entities += 1

    def _write_validated_entity(
        self, etype: EntityType, data: dict[str, object], idx: int
    ) -> None:
        self._positions[idx] = data["position"]
        self._entity_types[idx] = etype

        if etype == EntityType.BALL:
            self._is_static[idx] = False
            self._dynamic_mask[idx] = True
            self._velocities[idx] = data["velocity"]
            self._masses[idx] = data["mass"]
            self._restitutions[idx] = data["restitution"]
            self._drag_coeffs[idx] = data["drag_coefficient"]
            self._cross_sections[idx] = data["cross_sectional_area"]
            self._friction_coeffs[idx] = data["friction_coefficient"]
            self._enable_rotation[idx] = data["enable_rotation"]
            self._angular_velocities[idx] = data["angular_velocity"]
            self._orientations[idx] = data["orientation"]
            self._type_properties[EntityType.BALL]["radius"][idx] = data["radius"]
            self._type_properties[EntityType.BALL]["color"][idx] = data["color"]
        elif etype == EntityType.RECTANGLE_OBSTACLE:
            self._is_static[idx] = True
            self._dynamic_mask[idx] = False
            self._velocities[idx] = 0.0
            self._masses[idx] = 0.0
            self._enable_rotation[idx] = False
            self._angular_velocities[idx] = 0.0
            self._orientations[idx] = 0.0
            self._type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][idx] = (
                data["width"]
            )
            self._type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][idx] = (
                data["height"]
            )
            self._type_properties[EntityType.RECTANGLE_OBSTACLE]["depth"][idx] = (
                data["depth"]
            )
            self._type_properties[EntityType.RECTANGLE_OBSTACLE]["color"][idx] = (
                data["color"]
            )
            self._type_properties[EntityType.RECTANGLE_OBSTACLE][
                "friction_coefficient"
            ][idx] = data["friction_coefficient"]
            self._friction_coeffs[idx] = data["friction_coefficient"]
        elif etype == EntityType.CIRCLE_OBSTACLE:
            self._is_static[idx] = True
            self._dynamic_mask[idx] = False
            self._velocities[idx] = 0.0
            self._masses[idx] = 0.0
            self._enable_rotation[idx] = False
            self._angular_velocities[idx] = 0.0
            self._orientations[idx] = 0.0
            self._type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][idx] = data[
                "radius"
            ]
            self._type_properties[EntityType.CIRCLE_OBSTACLE]["color"][idx] = data[
                "color"
            ]
            self._type_properties[EntityType.CIRCLE_OBSTACLE][
                "friction_coefficient"
            ][idx] = data["friction_coefficient"]
            self._friction_coeffs[idx] = data["friction_coefficient"]

    def remove_entity(self, entity_id: str) -> None:
        if entity_id not in self._id_to_index:
            return
        idx = self._id_to_index[entity_id]
        last_idx = self._n_entities - 1
        if idx != last_idx:
            self._positions[idx] = self._positions[last_idx]
            self._entity_types[idx] = self._entity_types[last_idx]
            self._is_static[idx] = self._is_static[last_idx]
            self._dynamic_mask[idx] = self._dynamic_mask[last_idx]
            self._velocities[idx] = self._velocities[last_idx]
            self._accelerations[idx] = self._accelerations[last_idx]
            self._masses[idx] = self._masses[last_idx]
            self._restitutions[idx] = self._restitutions[last_idx]
            self._drag_coeffs[idx] = self._drag_coeffs[last_idx]
            self._cross_sections[idx] = self._cross_sections[last_idx]
            self._friction_coeffs[idx] = self._friction_coeffs[last_idx]
            self._enable_rotation[idx] = self._enable_rotation[last_idx]
            self._angular_velocities[idx] = self._angular_velocities[last_idx]
            self._orientations[idx] = self._orientations[last_idx]
            for _, props in self._type_properties.items():
                for key, arr in props.items():
                    if isinstance(arr, np.ndarray):
                        arr[idx] = arr[last_idx]
                    elif isinstance(arr, list):
                        arr[idx] = arr[last_idx]
            moved_id = self._entity_ids[last_idx]
            self._entity_ids[idx] = moved_id
            if moved_id is not None:
                self._id_to_index[moved_id] = idx
            self._applied_forces[idx] = list(self._applied_forces[last_idx])
        self._entity_ids[last_idx] = None
        self._applied_forces[last_idx] = []
        del self._id_to_index[entity_id]
        self._n_entities -= 1

    def clear(self) -> None:
        for i in range(self._n_entities):
            self._applied_forces[i].clear()
            self._entity_ids[i] = None
        self._n_entities = 0
        self._id_to_index.clear()

    def get_supported_entity_types(self) -> list[type]:
        return [
            Ball,
            RectangleObstacle,
            CircleObstacle,
        ]

    def get_entity_for_editing(self, entity_id: str) -> Entity | None:
        if entity_id not in self._id_to_index:
            return None
        idx = self._id_to_index[entity_id]
        entity_type = EntityType(self._entity_types[idx])
        d = self._dimensions
        if entity_type == EntityType.BALL:
            ang_vel = (
                self._angular_velocities[idx].copy()
                if d == 3
                else float(self._angular_velocities[idx])
            )
            orient = (
                self._orientations[idx].copy()
                if d == 3
                else float(self._orientations[idx])
            )
            return Ball(
                position=self._positions[idx].copy(),
                velocity=self._velocities[idx].copy(),
                radius=float(self._type_properties[EntityType.BALL]["radius"][idx]),
                mass=float(self._masses[idx]),
                color=self._type_properties[EntityType.BALL]["color"][idx],
                restitution=float(self._restitutions[idx]),
                drag_coefficient=float(self._drag_coeffs[idx]),
                friction_coefficient=float(self._friction_coeffs[idx]),
                enable_rotation=bool(self._enable_rotation[idx]),
                angular_velocity=ang_vel,
                orientation=orient,
                entity_id=entity_id,
            )
        if entity_type == EntityType.RECTANGLE_OBSTACLE:
            raw_depth = self._type_properties[EntityType.RECTANGLE_OBSTACLE]["depth"][
                idx
            ]
            depth_val = None if d == 2 or raw_depth is None else float(raw_depth)
            return RectangleObstacle(
                position=self._positions[idx].copy(),
                width=float(
                    self._type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][idx]
                ),
                height=float(
                    self._type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][idx]
                ),
                depth=depth_val,
                color=self._type_properties[EntityType.RECTANGLE_OBSTACLE]["color"][
                    idx
                ],
                friction_coefficient=float(self._friction_coeffs[idx]),
                entity_id=entity_id,
            )
        if entity_type == EntityType.CIRCLE_OBSTACLE:
            return CircleObstacle(
                position=self._positions[idx].copy(),
                radius=float(
                    self._type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][idx]
                ),
                color=self._type_properties[EntityType.CIRCLE_OBSTACLE]["color"][idx],
                friction_coefficient=float(self._friction_coeffs[idx]),
                entity_id=entity_id,
            )
        return None

    def update_entity_from_object(self, entity: Entity) -> bool:
        if entity is None or not isinstance(entity, Entity):
            return False
        if entity.id not in self._id_to_index:
            return False
        idx = self._id_to_index[entity.id]
        etype, validated = self._validate_entity_for_engine(entity)
        stored_type = EntityType(self._entity_types[idx])
        if etype != stored_type:
            raise ValueError(
                f"Cannot change entity type from {stored_type.name} to {etype.name}"
            )
        self._write_validated_entity(etype, validated, idx)
        return True
