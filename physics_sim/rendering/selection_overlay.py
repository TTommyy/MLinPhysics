from kivy.graphics import Color, Ellipse, Line

from physics_sim.core import LayoutRegion

from .layers import Layers

_BORDER_COLOR = (1.0, 0.85, 0.0, 1.0)
_CIRCLE_COLOR = (0.66, 0.56, 0.0, 1.0)
_CIRCLE_FILL = (1.0, 0.85, 0.0, 0.14)


class SelectionOverlay:
    """A border while entities can be selected, and the circle drawn around them."""

    def __init__(self, layers: Layers):
        self._group = layers.selection
        self.active = False
        self.circle: tuple[float, float, float] | None = None  # x, y and radius

    def draw(self, region: LayoutRegion) -> None:
        self._group.clear()
        if self.active:
            inside = (region.x + 1, region.y + 1, region.width - 2, region.height - 2)
            self._group.add(Color(*_BORDER_COLOR))
            self._group.add(Line(rectangle=inside, width=2.0))
        if self.circle is not None:
            x, y, radius = self.circle
            self._group.add(Color(*_CIRCLE_FILL))
            self._group.add(Ellipse(pos=(x - radius, y - radius), size=(2 * radius, 2 * radius)))
            self._group.add(Color(*_CIRCLE_COLOR))
            self._group.add(Line(circle=(x, y, radius), width=1.6))
