from abc import ABC, abstractmethod

from .viewport import Viewport


class GridRenderer(ABC):
    """Draws the coordinate grid and the surfaces it lies on, in one style."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Name of the style, as used in settings."""

    @abstractmethod
    def render(self, viewport: Viewport, visible: bool) -> None:
        """Draw the grid. Without it, only the outline of the simulation is drawn."""

    @abstractmethod
    def clear(self) -> None:
        """Remove everything this renderer has drawn."""
