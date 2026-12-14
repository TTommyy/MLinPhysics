from abc import abstractmethod

import numpy as np

from physics_sim.core import ForceField, ForceRenderer, Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.text import TextTextureCache

from .legend import StrengthLegend
from .markers import ForceMarkers


class KivyForceRenderer(ForceRenderer):
    """What all force styles share: the legend and the markers of forces.

    Each style is a subclass that draws the field itself.
    """

    @classmethod
    @abstractmethod
    def get_legend_colors(cls, strengths: np.ndarray) -> np.ndarray:
        """Red, green and blue (0..1) that this style uses for strengths (0..1)."""

    @abstractmethod
    def draw_field(self, viewport: Viewport, field: ForceField, time: float) -> None:
        """Draw the field, which has some force somewhere."""

    @abstractmethod
    def clear_field(self) -> None:
        """Remove the field."""

    def __init__(self, layers: Layers, text: TextTextureCache):
        colors = self.get_legend_colors(np.linspace(0.0, 1.0, 64))
        self._legend = StrengthLegend(layers, text, colors)
        self._markers = ForceMarkers(layers, text)

    def render(self, viewport: Viewport, field: ForceField, time: float) -> None:
        if field.strong > 0.0:
            self.draw_field(viewport, field, time)
            self._legend.draw(viewport, field.strong)
        else:
            self.clear_field()
            self._legend.clear()
        self._markers.draw(viewport, field.overlays)

    def clear(self) -> None:
        self.clear_field()
        self._legend.clear()
        self._markers.clear()
