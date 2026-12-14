from abc import ABC, abstractmethod

import numpy as np

from .force_field import ForceField
from .viewport import Viewport


class ForceRenderer(ABC):
    """Draws the force field in one style."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Name of the style, as used in settings."""

    @abstractmethod
    def render(self, viewport: Viewport, field: ForceField, time: float) -> None:
        """Draw the field as it is now. ``time`` is in seconds and drives animations."""

    @abstractmethod
    def clear(self) -> None:
        """Remove everything this renderer has drawn."""

    def tint_at(self, points: np.ndarray) -> np.ndarray | None:
        """What the drawn field puts between the viewer and each of the 3D points.

        Returns red, green, blue and opacity (0..1) per point, or ``None`` if this
        style never covers anything.
        """
        return None
