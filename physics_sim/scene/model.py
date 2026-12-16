"""What scene files contain. No Kivy, no engine dependencies."""

from dataclasses import dataclass

from physics_sim.core import SceneData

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


def format_size(size: int) -> str:
    """For example ``31 MB``, or ``0.4 MB`` below 1 MB. At least ``0.1 MB``."""
    tenths = max(1, round(size / 100_000))
    return f"{tenths / 10} MB" if tenths < 10 else f"{round(size / 1_000_000)} MB"


def ball_ids(scene: SceneData) -> list[str]:
    return scene.groups["ball"]["id"].tolist() if "ball" in scene.groups else []
