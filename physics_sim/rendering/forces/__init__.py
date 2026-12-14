"""Force styles. To add one, implement it and add it to the list here."""

from physics_sim.core import ForceRenderer

from .arrows import ArrowForces
from .flow import FlowForces
from .heat import HeatForces

__all__: list[str] = ["ArrowForces", "FlowForces", "HeatForces", "get_supported_force_renderers"]


def get_supported_force_renderers() -> list[type[ForceRenderer]]:
    """The first one is the default."""
    return [FlowForces, ArrowForces, HeatForces]
