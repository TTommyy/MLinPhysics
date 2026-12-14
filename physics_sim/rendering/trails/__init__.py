"""Trail styles. To add one, implement it and add it to the list here."""

from physics_sim.core import TrailRenderer

from .dots import DotTrails
from .fade import FadeTrails
from .line import LineTrails

__all__: list[str] = ["DotTrails", "FadeTrails", "LineTrails", "get_supported_trails"]


def get_supported_trails() -> list[type[TrailRenderer]]:
    """The first one is the default."""
    return [LineTrails, DotTrails, FadeTrails]
