from abc import ABC, abstractmethod

from .trails import ShownTrails
from .viewport import Viewport


class TrailRenderer(ABC):
    """Draws the paths of balls in one style."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Name of the style, as used in settings."""

    @abstractmethod
    def render(self, viewport: Viewport, trails: ShownTrails) -> None:
        """Draw the trails up to the shown step."""

    @abstractmethod
    def clear(self) -> None:
        """Remove everything this renderer has drawn. Costs nothing if that is nothing."""
