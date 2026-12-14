"""What the Scenes view shows for each save and load."""

import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from physics_sim.core import SceneData

from .model import KIND_FULL, SCENE_EXTENSION, format_counts

ACTION_SAVED = "saved"
ACTION_LOADED = "loaded"

_GROUP_LABELS = (
    ("ball", "Ball", "Balls"),
    ("rect", "Rectangle", "Rectangles"),
    ("circle", "Circle", "Circles"),
)


@dataclass(eq=False)
class SceneRecord:
    action: str
    kind: str
    name: str
    occurred_at: datetime
    saved_at: str
    author: str
    group_counts: dict[str, int]
    force_names: list[str]
    expanded: bool = False

    def tag_line(self) -> str:
        time = self.occurred_at.astimezone().strftime("%H:%M")
        return f"[{self.action.upper()}] {self.name} {time}"

    def contents_line(self) -> str:
        marker = "[-]" if self.expanded else "[+]"
        entities = sum(self.group_counts.values())
        label = "FULL SCENE" if self.kind == KIND_FULL else "PARTIAL SCENE"
        return f"{marker} [{label}] {format_counts(entities, len(self.force_names))}"

    def detail_lines(self) -> list[str]:
        lines = []
        for group, singular, plural in _GROUP_LABELS:
            count = self.group_counts.get(group, 0)
            if count:
                lines.append(f"{count} {singular if count == 1 else plural}")
        for name, count in Counter(self.force_names).items():
            lines.append(name if count == 1 else f"{count} {name}")
        return lines

    def author_line(self) -> str:
        saved = datetime.fromisoformat(self.saved_at).astimezone()
        date = f"{saved.day} {saved:%B %Y}"
        return f"[Author] {self.author} {date}" if self.author else f"[Saved] {date}"


def record_from_scene(
    action: str, path: str, scene: SceneData, occurred_at: datetime | None = None
) -> SceneRecord:
    name = os.path.basename(path)
    if name.lower().endswith(SCENE_EXTENSION):
        name = name[: -len(SCENE_EXTENSION)]
    return SceneRecord(
        action=action,
        kind=scene.kind,
        name=name,
        occurred_at=occurred_at or datetime.now().astimezone(),
        saved_at=scene.saved_at,
        author=scene.author,
        group_counts={
            group: len(columns["id"]) for group, columns in scene.groups.items()
        },
        force_names=[force.type for force in scene.forces],
    )
