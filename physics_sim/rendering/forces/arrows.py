import numpy as np

from physics_sim.core import ForceField, Viewport, lattice
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.strength_colors import ramp
from physics_sim.rendering.shared.text import TextTextureCache

from .arrow_mesh import ArrowMesh, place_arrows
from .base import KivyForceRenderer

_SPACING = {2: 62.0, 3: 100.0}  # pixels


class ArrowForces(KivyForceRenderer):
    """Arrows, longer and darker where the force is stronger."""

    @classmethod
    def get_name(cls) -> str:
        return "arrows"

    @classmethod
    def get_legend_colors(cls, strengths: np.ndarray) -> np.ndarray:
        return ramp(0.18 + 0.82 * strengths)

    def __init__(self, layers: Layers, text: TextTextureCache):
        super().__init__(layers, text)
        self._mesh = ArrowMesh()
        layers.field.add(self._mesh.instructions)

    def clear_field(self) -> None:
        self._mesh.clear()

    def draw_field(self, viewport: Viewport, field: ForceField, time: float) -> None:
        spacing = _SPACING[viewport.dimensions] / viewport.pixels_per_unit
        points = lattice(viewport.bounds, spacing)
        directions, strengths = field.directions_and_strengths(points)
        shown = strengths > 0.0
        if not shown.any():
            self.clear_field()
            return
        points, directions, strengths = points[shown], directions[shown], strengths[shown]
        lengths = (0.30 + 0.70 * strengths) * 0.8 * spacing
        start, end, opacities, widths, order = place_arrows(
            viewport, points, directions, lengths, width=2.7
        )
        self._mesh.draw(start, end, strengths[order], opacities, widths)
