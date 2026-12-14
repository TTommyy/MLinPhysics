from kivy.graphics import Color, Line, Rectangle

from physics_sim.core import Viewport

from .layers import Layers

_VIEWPORT_COLOR = (0.95, 0.95, 0.96, 1.0)
_AREA_COLOR = (1.0, 1.0, 1.0, 1.0)
_AREA_BORDER_COLOR = (0.55, 0.55, 0.58, 1.0)


class Background:
    """The viewport's background and, in 2D, the area of the simulation."""

    def __init__(self, layers: Layers):
        self._group = layers.background

    def draw(self, viewport: Viewport) -> None:
        region = viewport.region
        self._group.clear()
        self._group.add(Color(*_VIEWPORT_COLOR))
        self._group.add(Rectangle(pos=(region.x, region.y), size=(region.width, region.height)))
        if viewport.dimensions == 2:
            x, y = viewport.to_screen(0.0 * viewport.bounds)
            width, height = viewport.bounds * viewport.pixels_per_unit
            self._group.add(Color(*_AREA_COLOR))
            self._group.add(Rectangle(pos=(x, y), size=(width, height)))
            self._group.add(Color(*_AREA_BORDER_COLOR))
            self._group.add(Line(rectangle=(x, y, width, height), width=1.2))
