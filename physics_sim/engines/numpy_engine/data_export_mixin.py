import numpy as np

from .types import EntityType

TYPE_NAMES = {int(etype): etype.name for etype in EntityType}


def to_python(values: np.ndarray) -> list:
    """Convert a whole column at once: floats for 1D arrays, tuples for 2D ones."""
    rows = values.tolist()
    return list(map(tuple, rows)) if values.ndim == 2 else rows


class DataExportMixin:
    _dimensions: int

    def get_render_data(self) -> list[dict]:
        n = self._n_entities
        is_3d = self._dimensions == 3
        balls = self._type_properties[EntityType.BALL]
        rects = self._type_properties[EntityType.RECTANGLE_OBSTACLE]
        circles = self._type_properties[EntityType.CIRCLE_OBSTACLE]

        types = self._entity_types[:n].tolist()
        positions = to_python(self._positions[:n])
        ball_radii = balls["radius"][:n].tolist()
        rotation_enabled = self._enable_rotation[:n].tolist()
        orientations = to_python(self._orientations[:n])
        angular_velocities = to_python(self._angular_velocities[:n])

        render_data: list[dict] = []
        for i, etype in enumerate(types):
            entry: dict = {
                "id": self._entity_ids[i],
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

    def get_inventory_data(self) -> list[dict]:
        rows = np.flatnonzero(self._dynamic_mask[: self._n_entities])
        columns = zip(
            rows.tolist(),
            self._entity_types[rows].tolist(),
            self._masses[rows].tolist(),
            to_python(self._positions[rows]),
            to_python(self._velocities[rows]),
            np.linalg.norm(self._velocities[rows], axis=1).tolist(),
            to_python(self._accelerations[rows]),
            self._type_properties[EntityType.BALL]["radius"][rows].tolist(),
            self._restitutions[rows].tolist(),
            self._enable_rotation[rows].tolist(),
            to_python(self._angular_velocities[rows]),
            to_python(self._orientations[rows]),
            self._applied_forces_of(rows),
        )
        data: list[dict] = []
        for (
            i, etype, mass, position, velocity, speed, acceleration,
            radius, restitution, rotation_enabled, angular_velocity, orientation,
            applied_forces,
        ) in columns:  # fmt: skip
            entry: dict = {
                "id": self._entity_ids[i],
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

    def _applied_forces_of(self, rows: np.ndarray) -> list[list[dict]]:
        """Forces of the last step on each of the given entities."""
        forces: list[list[dict]] = [[] for _ in rows]
        force_rows = self._force_rows[rows]
        # Entities added since the last step have no forces yet
        has_forces = np.flatnonzero(force_rows >= 0)
        for name, all_vectors in self._applied_forces:
            vectors = all_vectors[force_rows[has_forces]]
            for i, vector, magnitude in zip(
                has_forces.tolist(),
                to_python(vectors),
                np.linalg.norm(vectors, axis=1).tolist(),
            ):
                forces[i].append({"name": name, "vector": vector, "magnitude": magnitude})
        return forces

    def get_entity_counts_by_type(self) -> dict[str, int]:
        """Number of entities of each type, in the order the types first appear."""
        types, first_rows, counts = np.unique(
            self._entity_types[: self._n_entities], return_index=True, return_counts=True
        )
        order = np.argsort(first_rows)
        return {
            TYPE_NAMES[etype]: count
            for etype, count in zip(types[order].tolist(), counts[order].tolist())
        }
