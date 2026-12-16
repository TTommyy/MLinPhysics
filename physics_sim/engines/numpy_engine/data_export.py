import numpy as np

from physics_sim.core import BallStates

from .columns import to_python
from .entity_store import EntityStore
from .force_system import ForceSystem
from .types import TYPE_NAMES, EntityType


class DataExport:
    """Describes entities for drawing and for the panels."""

    def __init__(self, store: EntityStore, force_system: ForceSystem):
        self._store = store
        self._force_system = force_system
        self._balls_revision = -1
        self._ball_rows = np.empty(0, dtype=np.intp)
        self._ball_ids: list[str] = []

    def render_data(self) -> list[dict]:
        store = self._store
        n = store.count
        is_3d = store.dimensions == 3
        balls = store.type_properties[EntityType.BALL]
        rects = store.type_properties[EntityType.RECTANGLE_OBSTACLE]
        circles = store.type_properties[EntityType.CIRCLE_OBSTACLE]

        types = store.entity_types[:n].tolist()
        positions = to_python(store.positions[:n])
        ball_radii = balls["radius"][:n].tolist()
        rotation_enabled = store.enable_rotation[:n].tolist()
        orientations = to_python(store.orientations[:n])
        angular_velocities = to_python(store.angular_velocities[:n])

        render_data: list[dict] = []
        for i, etype in enumerate(types):
            entry: dict = {
                "id": store.ids[i],
                "type": TYPE_NAMES[etype],
                "position": positions[i],
            }
            if etype == EntityType.BALL:
                entry["render_type"] = "sphere" if is_3d else "circle"
                entry["radius"] = ball_radii[i]
                entry["color"] = balls["color"][i]
                entry["enable_rotation"] = rotation_enabled[i]
                entry["orientation"] = orientations[i]
                entry["angular_velocity"] = angular_velocities[i]
            elif etype == EntityType.RECTANGLE_OBSTACLE:
                entry["render_type"] = "box" if is_3d else "rectangle"
                entry["width"] = float(rects["width"][i])
                entry["height"] = float(rects["height"][i])
                entry["color"] = rects["color"][i]
                if is_3d:
                    entry["depth"] = float(rects["depth"][i])
            elif etype == EntityType.CIRCLE_OBSTACLE:
                entry["render_type"] = "sphere_static" if is_3d else "circle_static"
                entry["radius"] = float(circles["radius"][i])
                entry["color"] = circles["color"][i]
            render_data.append(entry)
        return render_data

    def ball_states(self) -> BallStates:
        store = self._store
        if store.revision != self._balls_revision:
            n = store.count
            self._ball_rows = np.flatnonzero(store.entity_types[:n] == EntityType.BALL)
            self._ball_ids = [store.ids[row] for row in self._ball_rows.tolist()]
            self._balls_revision = store.revision
        rows = self._ball_rows
        return BallStates(
            ids=self._ball_ids,
            positions=store.positions.take(rows, axis=0),
            orientations=store.orientations.take(rows, axis=0),
        )

    def inventory(self) -> list[dict]:
        store = self._store
        rows = np.flatnonzero(store.dynamic_mask[: store.count])
        columns = zip(
            rows.tolist(),
            store.entity_types[rows].tolist(),
            store.masses[rows].tolist(),
            to_python(store.positions[rows]),
            to_python(store.velocities[rows]),
            np.linalg.norm(store.velocities[rows], axis=1).tolist(),
            to_python(store.accelerations[rows]),
            store.type_properties[EntityType.BALL]["radius"][rows].tolist(),
            store.restitutions[rows].tolist(),
            store.enable_rotation[rows].tolist(),
            to_python(store.angular_velocities[rows]),
            to_python(store.orientations[rows]),
            self._force_system.applied_to(rows),
        )
        data: list[dict] = []
        for (
            i, etype, mass, position, velocity, speed, acceleration,
            radius, restitution, rotation_enabled, angular_velocity, orientation,
            applied_forces,
        ) in columns:  # fmt: skip
            entry: dict = {
                "id": store.ids[i],
                "type": TYPE_NAMES[etype],
                "mass": mass,
                "position": position,
                "velocity": velocity,
                "speed": speed,
                "acceleration": acceleration,
                "applied_forces": applied_forces,
            }
            if etype == EntityType.BALL:
                entry["radius"] = radius
                entry["restitution"] = restitution
                entry["enable_rotation"] = rotation_enabled
                entry["angular_velocity"] = angular_velocity
                entry["orientation"] = orientation
            data.append(entry)
        return data

    def scene_inventory(self) -> list[dict]:
        """Every entity, including obstacles, in engine order."""
        store = self._store
        n = store.count
        balls = store.type_properties[EntityType.BALL]
        types = store.entity_types[:n].tolist()
        positions = to_python(store.positions[:n])
        velocities = to_python(store.velocities[:n])
        masses = store.masses[:n].tolist()
        ball_radii = balls["radius"][:n].tolist()

        data: list[dict] = []
        for i, etype in enumerate(types):
            entry: dict = {
                "id": store.ids[i],
                "type": TYPE_NAMES[etype],
                "position": positions[i],
            }
            if etype == EntityType.BALL:
                entry["mass"] = masses[i]
                entry["radius"] = ball_radii[i]
                entry["velocity"] = velocities[i]
            elif etype == EntityType.RECTANGLE_OBSTACLE:
                props = store.type_properties[EntityType.RECTANGLE_OBSTACLE]
                entry["width"] = float(props["width"][i])
                entry["height"] = float(props["height"][i])
                if store.dimensions == 3:
                    entry["depth"] = float(props["depth"][i])
            else:
                props = store.type_properties[EntityType.CIRCLE_OBSTACLE]
                entry["radius"] = float(props["radius"][i])
            data.append(entry)
        return data

    def counts_by_type(self) -> dict[str, int]:
        """Number of entities of each type, in the order the types first appear."""
        types, first_rows, counts = np.unique(
            self._store.entity_types[: self._store.count],
            return_index=True,
            return_counts=True,
        )
        order = np.argsort(first_rows)
        return {
            TYPE_NAMES[etype]: count
            for etype, count in zip(types[order].tolist(), counts[order].tolist())
        }
