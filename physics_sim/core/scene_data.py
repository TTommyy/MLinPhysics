"""What engines export and import. How it is stored in files is up to ``scene``."""

from dataclasses import dataclass, field

import numpy as np

ParamValue = bool | int | float | list[float]


@dataclass
class ForceRecord:
    type: str
    params: dict[str, ParamValue]
    state: dict[str, float] = field(default_factory=dict)


@dataclass
class SavedTrailBlock:
    steps_ago: int  # from its first row to when the scene was saved
    ids: list[str]
    positions: np.ndarray  # (rows, balls, dimensions), float32


@dataclass
class SavedTrails:
    chosen: list[str]
    blocks: list[SavedTrailBlock]
    mode: str | None = None  # only in full scenes


@dataclass
class SceneData:
    kind: str
    dimensions: int
    bounds: tuple[float, ...]
    sim_time: float
    friction_enabled: bool
    saved_at: str
    author: str
    order: list[str]
    groups: dict[str, dict[str, np.ndarray]]
    forces: list[ForceRecord]
    trails: SavedTrails | None = None  # engines leave it empty


@dataclass
class ImportReport:
    added: int = 0
    skipped_out_of_bounds: int = 0
    ids_reassigned: int = 0
    forces_added: list[str] = field(default_factory=list)
    forces_replaced: list[str] = field(default_factory=list)
    new_ids: dict[str, str] = field(default_factory=dict)  # saved id -> id now, if it changed
    skipped_ids: list[str] = field(default_factory=list)
