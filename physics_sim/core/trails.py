"""What is recorded of the paths of balls, and what renderers read of it."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TrailBlock:
    """Positions of the same balls over some steps. Only rows of one block are connected."""

    key: int  # unique and in the order of blocks(), and only changes with the revision
    first_step: int  # step of the first row
    ids: list[str]  # "" for a ball whose trail was forgotten
    positions: np.ndarray  # (rows, balls, dimensions), float32, only the recorded rows


class TrailHistory(ABC):
    """What renderers can read of the recorded trails."""

    @property
    @abstractmethod
    def revision(self) -> int:
        """Changes whenever anything but adding rows happened, except dropping old blocks."""

    @abstractmethod
    def blocks(self) -> list[TrailBlock]:
        """Ordered by their last step."""


@dataclass(frozen=True)
class ShownTrails:
    history: TrailHistory
    colors: dict[str, tuple]  # the balls to show, with their colors as in the render data
    step: float  # what is on screen, with the part between two steps
    timestep: float  # seconds per step
