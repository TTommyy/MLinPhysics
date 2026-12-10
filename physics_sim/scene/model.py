"""In-memory form of a scene file. No Kivy, no engine dependencies."""

from dataclasses import dataclass, field

import numpy as np

SCENE_EXTENSION = ".pscene"
FORMAT_VERSION = 1

KIND_FULL = "full"
KIND_PARTIAL = "partial"
SCENE_KINDS = (KIND_FULL, KIND_PARTIAL)

GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "ball": (
        "id",
        "position",
        "velocity",
        "radius",
        "mass",
        "restitution",
        "drag",
        "friction",
        "rotation_enabled",
        "angular_velocity",
        "orientation",
        "color",
    ),
    "rect": ("id", "position", "width", "height", "depth", "friction", "color"),
    "circle": ("id", "position", "radius", "friction", "color"),
}


class SceneFileError(Exception):
    """A scene file could not be read, written or understood."""


ParamValue = bool | int | float | list[float]


@dataclass
class ForceRecord:
    type: str
    params: dict[str, ParamValue]
    state: dict[str, float] = field(default_factory=dict)


@dataclass
class SceneData:
    kind: str
    dimensions: int
    bounds: tuple[float, ...]
    sim_time: float
    friction_enabled: bool
    bvh_enabled: bool
    saved_at: str
    author: str
    order: list[str]
    groups: dict[str, dict[str, np.ndarray]]
    forces: list[ForceRecord]


@dataclass
class ImportReport:
    added: int = 0
    skipped_out_of_bounds: int = 0
    ids_reassigned: int = 0
    forces_added: list[str] = field(default_factory=list)
    forces_replaced: list[str] = field(default_factory=list)


@dataclass
class SceneSummary:
    kind: str
    dimensions: int
    entity_count: int
    force_count: int


def format_counts(entities: int, forces: int) -> str:
    """For example ``1 entity, 2 forces``."""
    entity_word = "entity" if entities == 1 else "entities"
    force_word = "force" if forces == 1 else "forces"
    return f"{entities} {entity_word}, {forces} {force_word}"
