import numpy as np

from .types import EntityType


class DataExportMixin:
    _dimensions: int

    def get_render_data(self) -> list[dict]:
        render_data: list[dict] = []
        d = self._dimensions
        is_3d = d == 3

        for i in range(self._n_entities):
            entity_type = EntityType(self._entity_types[i])
            base: dict = {
                "id": self._entity_ids[i],
                "type": entity_type.name,
                "position": tuple(float(x) for x in self._positions[i]),
            }
            if entity_type == EntityType.BALL:
                orient = (
                    tuple(float(x) for x in self._orientations[i])
                    if is_3d
                    else float(self._orientations[i])
                )
                ang_vel = (
                    tuple(float(x) for x in self._angular_velocities[i])
                    if is_3d
                    else float(self._angular_velocities[i])
                )
                base.update({
                    "render_type": "sphere" if is_3d else "circle",
                    "radius": float(
                        self._type_properties[EntityType.BALL]["radius"][i]
                    ),
                    "color": self._type_properties[EntityType.BALL]["color"][i],
                    "enable_rotation": bool(self._enable_rotation[i]),
                    "orientation": orient,
                    "angular_velocity": ang_vel,
                })
            elif entity_type == EntityType.RECTANGLE_OBSTACLE:
                rect_data: dict = {
                    "render_type": "box" if is_3d else "rectangle",
                    "width": float(
                        self._type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][i]
                    ),
                    "height": float(
                        self._type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][
                            i
                        ]
                    ),
                    "color": self._type_properties[EntityType.RECTANGLE_OBSTACLE][
                        "color"
                    ][i],
                }
                if is_3d:
                    rect_data["depth"] = float(
                        self._type_properties[EntityType.RECTANGLE_OBSTACLE]["depth"][i]
                    )
                base.update(rect_data)
            elif entity_type == EntityType.CIRCLE_OBSTACLE:
                base.update({
                    "render_type": "sphere_static" if is_3d else "circle_static",
                    "radius": float(
                        self._type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][i]
                    ),
                    "color": self._type_properties[EntityType.CIRCLE_OBSTACLE]["color"][
                        i
                    ],
                })
            render_data.append(base)
        return render_data

    def get_inventory_data(self) -> list[dict]:
        data: list[dict] = []
        is_3d = self._dimensions == 3

        for i in range(self._n_entities):
            if not self._dynamic_mask[i]:
                continue
            entity_type = EntityType(self._entity_types[i])
            entry: dict = {
                "id": self._entity_ids[i],
                "type": entity_type.name,
                "mass": float(self._masses[i]),
                "position": tuple(float(x) for x in self._positions[i]),
                "velocity": tuple(float(x) for x in self._velocities[i]),
                "speed": float(np.linalg.norm(self._velocities[i])),
                "acceleration": tuple(float(x) for x in self._accelerations[i]),
                "applied_forces": [
                    {
                        "name": name,
                        "vector": tuple(float(x) for x in vec),
                        "magnitude": float(np.linalg.norm(vec)),
                    }
                    for name, vec in self._applied_forces[i]
                ],
            }
            if entity_type == EntityType.BALL:
                entry["radius"] = float(
                    self._type_properties[EntityType.BALL]["radius"][i]
                )
                entry["restitution"] = float(self._restitutions[i])
                entry["enable_rotation"] = bool(self._enable_rotation[i])
                entry["angular_velocity"] = (
                    tuple(float(x) for x in self._angular_velocities[i])
                    if is_3d
                    else float(self._angular_velocities[i])
                )
                entry["orientation"] = (
                    tuple(float(x) for x in self._orientations[i])
                    if is_3d
                    else float(self._orientations[i])
                )
            data.append(entry)
        return data

    def get_entity_counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for i in range(self._n_entities):
            name = EntityType(self._entity_types[i]).name
            counts[name] = counts.get(name, 0) + 1
        return counts
