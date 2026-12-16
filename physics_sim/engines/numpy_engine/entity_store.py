import numpy as np

from physics_sim.core import Entity
from physics_sim.entities import Ball, CircleObstacle, RectangleObstacle

from .constants import INITIAL_CAPACITY
from .entity_validation import validate_entity
from .types import EntityType

# Arrays with one row per entity
_COLUMNS = (
    "positions",
    "velocities",
    "accelerations",
    "entity_types",
    "dynamic_mask",
    "masses",
    "restitutions",
    "drag_coeffs",
    "cross_sections",
    "friction_coeffs",
    "enable_rotation",
    "angular_velocities",
    "orientations",
    "force_rows",
)


def _resize_zero(arr: np.ndarray, rows: int) -> np.ndarray:
    out = np.zeros((rows, *arr.shape[1:]), dtype=arr.dtype)
    out[: len(arr)] = arr
    return out


class EntityStore:
    """All entities as arrays, with one row per entity.

    Only the first ``count`` rows are in use. The rest is room for more entities. Adding
    an entity can replace the arrays with larger ones, and removing one moves the last
    entity into its row, so don't keep arrays or rows from one step to the next.
    """

    def __init__(self, dimensions: int):
        self.dimensions = dimensions
        self.count: int = 0
        self.revision: int = 0  # changes when entities are added, removed or cleared
        self._capacity: int = INITIAL_CAPACITY
        n, d = self._capacity, dimensions
        angular_shape = (n, 3) if d == 3 else (n,)

        self.positions: np.ndarray = np.zeros((n, d), dtype=np.float64)
        self.velocities: np.ndarray = np.zeros((n, d), dtype=np.float64)
        self.accelerations: np.ndarray = np.zeros((n, d), dtype=np.float64)
        self.entity_types: np.ndarray = np.zeros(n, dtype=np.int32)
        self.dynamic_mask: np.ndarray = np.zeros(n, dtype=bool)
        self.masses: np.ndarray = np.zeros(n, dtype=np.float64)
        self.restitutions: np.ndarray = np.zeros(n, dtype=np.float64)
        self.drag_coeffs: np.ndarray = np.zeros(n, dtype=np.float64)
        self.cross_sections: np.ndarray = np.zeros(n, dtype=np.float64)
        self.friction_coeffs: np.ndarray = np.zeros(n, dtype=np.float64)
        self.enable_rotation: np.ndarray = np.zeros(n, dtype=bool)
        self.angular_velocities: np.ndarray = np.zeros(angular_shape, dtype=np.float64)
        self.orientations: np.ndarray = np.zeros(angular_shape, dtype=np.float64)
        # Row of the entity among the dynamic ones of the last step, -1 if it wasn't there
        self.force_rows: np.ndarray = np.full(n, -1, dtype=np.int64)

        self.type_properties: dict[EntityType, dict] = {
            EntityType.BALL: {
                "radius": np.zeros(self._capacity, dtype=np.float64),
                "color": [None] * self._capacity,
            },
            EntityType.RECTANGLE_OBSTACLE: {
                "width": np.zeros(self._capacity, dtype=np.float64),
                "height": np.zeros(self._capacity, dtype=np.float64),
                "depth": [None] * self._capacity,
                "color": [None] * self._capacity,
                "friction_coefficient": np.zeros(self._capacity, dtype=np.float64),
            },
            EntityType.CIRCLE_OBSTACLE: {
                "radius": np.zeros(self._capacity, dtype=np.float64),
                "color": [None] * self._capacity,
                "friction_coefficient": np.zeros(self._capacity, dtype=np.float64),
            },
        }

        self.ids: list[str | None] = [None] * self._capacity
        self._rows: dict[str, int] = {}

    def row_of(self, entity_id: str) -> int | None:
        return self._rows.get(entity_id)

    # ------------------------------------------------------------------ changing
    def add(self, entity: Entity) -> None:
        etype, validated = validate_entity(entity, self.dimensions)
        entity_id = getattr(entity, "id", None)
        if not isinstance(entity_id, str) or not entity_id:
            raise ValueError(f"Invalid entity id: {entity_id!r}")
        if entity_id in self._rows:
            raise ValueError(f"Duplicate entity id: {entity_id!r}")

        if self.count >= self._capacity:
            self._grow()

        idx = self.count
        self._write(etype, validated, idx)
        self.accelerations[idx] = 0.0
        self.force_rows[idx] = -1
        self.ids[idx] = entity_id
        self._rows[entity_id] = idx
        self.count += 1
        self.revision += 1

    def update(self, entity: Entity) -> bool:
        """Take over the values of ``entity``. ``False`` if there is none with its id."""
        if entity is None or not isinstance(entity, Entity):
            return False
        if entity.id not in self._rows:
            return False
        idx = self._rows[entity.id]
        etype, validated = validate_entity(entity, self.dimensions)
        stored_type = EntityType(self.entity_types[idx])
        if etype != stored_type:
            raise ValueError(
                f"Cannot change entity type from {stored_type.name} to {etype.name}"
            )
        self._write(etype, validated, idx)
        return True

    def remove(self, entity_id: str) -> None:
        if entity_id not in self._rows:
            return
        idx = self._rows.pop(entity_id)
        last_idx = self.count - 1
        if idx != last_idx:
            for name in _COLUMNS:
                column = getattr(self, name)
                column[idx] = column[last_idx]
            for props in self.type_properties.values():
                for column in props.values():
                    column[idx] = column[last_idx]
            moved_id = self.ids[last_idx]
            self.ids[idx] = moved_id
            self._rows[moved_id] = idx
        self.ids[last_idx] = None
        self.count -= 1
        self.revision += 1

    def clear(self) -> None:
        self.ids = [None] * self._capacity
        self.count = 0
        self.revision += 1
        self._rows.clear()

    def _grow(self) -> None:
        new_capacity = self._capacity * 2
        extra = new_capacity - self._capacity
        for name in _COLUMNS:
            setattr(self, name, _resize_zero(getattr(self, name), new_capacity))
        for props in self.type_properties.values():
            for key, column in props.items():
                if isinstance(column, np.ndarray):
                    props[key] = _resize_zero(column, new_capacity)
                else:
                    column.extend([None] * extra)
        self.ids.extend([None] * extra)
        self._capacity = new_capacity

    def _write(self, etype: EntityType, data: dict[str, object], idx: int) -> None:
        props = self.type_properties[etype]
        self.positions[idx] = data["position"]
        self.entity_types[idx] = etype
        self.friction_coeffs[idx] = data["friction_coefficient"]
        props["color"][idx] = data["color"]

        if etype == EntityType.BALL:
            self.dynamic_mask[idx] = True
            self.velocities[idx] = data["velocity"]
            self.masses[idx] = data["mass"]
            self.restitutions[idx] = data["restitution"]
            self.drag_coeffs[idx] = data["drag_coefficient"]
            self.cross_sections[idx] = data["cross_sectional_area"]
            self.enable_rotation[idx] = data["enable_rotation"]
            self.angular_velocities[idx] = data["angular_velocity"]
            self.orientations[idx] = data["orientation"]
            props["radius"][idx] = data["radius"]
            return

        self.dynamic_mask[idx] = False
        self.velocities[idx] = 0.0
        self.masses[idx] = 0.0
        self.enable_rotation[idx] = False
        self.angular_velocities[idx] = 0.0
        self.orientations[idx] = 0.0
        props["friction_coefficient"][idx] = data["friction_coefficient"]
        if etype == EntityType.RECTANGLE_OBSTACLE:
            props["width"][idx] = data["width"]
            props["height"][idx] = data["height"]
            props["depth"][idx] = data["depth"]
        else:
            props["radius"][idx] = data["radius"]

    # ------------------------------------------------------------------ reading
    def get(self, entity_id: str) -> Entity | None:
        if entity_id not in self._rows:
            return None
        idx = self._rows[entity_id]
        entity_type = EntityType(self.entity_types[idx])
        d = self.dimensions
        if entity_type == EntityType.BALL:
            ang_vel = (
                self.angular_velocities[idx].copy()
                if d == 3
                else float(self.angular_velocities[idx])
            )
            orient = (
                self.orientations[idx].copy()
                if d == 3
                else float(self.orientations[idx])
            )
            return Ball(
                position=self.positions[idx].copy(),
                velocity=self.velocities[idx].copy(),
                radius=float(self.type_properties[EntityType.BALL]["radius"][idx]),
                mass=float(self.masses[idx]),
                color=self.type_properties[EntityType.BALL]["color"][idx],
                restitution=float(self.restitutions[idx]),
                drag_coefficient=float(self.drag_coeffs[idx]),
                friction_coefficient=float(self.friction_coeffs[idx]),
                enable_rotation=bool(self.enable_rotation[idx]),
                angular_velocity=ang_vel,
                orientation=orient,
                entity_id=entity_id,
            )
        if entity_type == EntityType.RECTANGLE_OBSTACLE:
            raw_depth = self.type_properties[EntityType.RECTANGLE_OBSTACLE]["depth"][
                idx
            ]
            depth_val = None if d == 2 or raw_depth is None else float(raw_depth)
            return RectangleObstacle(
                position=self.positions[idx].copy(),
                width=float(
                    self.type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][idx]
                ),
                height=float(
                    self.type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][idx]
                ),
                depth=depth_val,
                color=self.type_properties[EntityType.RECTANGLE_OBSTACLE]["color"][idx],
                friction_coefficient=float(self.friction_coeffs[idx]),
                entity_id=entity_id,
            )
        if entity_type == EntityType.CIRCLE_OBSTACLE:
            return CircleObstacle(
                position=self.positions[idx].copy(),
                radius=float(
                    self.type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][idx]
                ),
                color=self.type_properties[EntityType.CIRCLE_OBSTACLE]["color"][idx],
                friction_coefficient=float(self.friction_coeffs[idx]),
                entity_id=entity_id,
            )
        return None
