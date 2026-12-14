"""Grid styles. To add one, implement it and add it to the list here."""

from physics_sim.core import GridRenderer

from .dots import DotGrid
from .minimal import MinimalGrid
from .ruled import RuledGrid

__all__: list[str] = ["DotGrid", "MinimalGrid", "RuledGrid", "get_supported_grids"]


def get_supported_grids() -> list[type[GridRenderer]]:
    """The first one is the default."""
    return [RuledGrid, DotGrid, MinimalGrid]
