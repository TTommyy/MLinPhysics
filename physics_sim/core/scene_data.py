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


@dataclass
class ImportReport:
    added: int = 0
    skipped_out_of_bounds: int = 0
    ids_reassigned: int = 0
    forces_added: list[str] = field(default_factory=list)
    forces_replaced: list[str] = field(default_factory=list)
