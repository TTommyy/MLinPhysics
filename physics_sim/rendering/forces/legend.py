import numpy as np
from kivy.graphics import Color, Rectangle
from kivy.graphics.texture import Texture
from kivy.graphics.vertex_instructions import RoundedRectangle

from physics_sim.core import Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.text import TEXT_COLOR, TextTextureCache, add_text
from physics_sim.ui.utils import format_number

_BAR_SIZE = (150, 8)
_FONT_SIZE = 13


class StrengthLegend:
    """A color bar from no force to a strong one, in the upper right corner."""

    def __init__(self, layers: Layers, text: TextTextureCache, colors: np.ndarray):
        """``colors`` are red, green and blue (0..1) from no force to a strong one."""
        self._group = layers.legend
        self._text = text
        self._bar = Texture.create(size=(len(colors), 1), colorfmt="rgb")
        self._bar.blit_buffer(
            np.round(colors * 255.0).astype(np.uint8).tobytes(), colorfmt="rgb", bufferfmt="ubyte"
        )
        self._drawn: tuple | None = None

    def clear(self) -> None:
        if self._drawn is not None:
            self._group.clear()
            self._drawn = None

    def draw(self, viewport: Viewport, strong: float) -> None:
        """``strong`` is in newtons."""
        region = viewport.region
        key = (format_number(strong), region.right, region.top)
        if key == self._drawn:
            return
        self._drawn = key

        title = self._text.get("Force on 1 kg", _FONT_SIZE, TEXT_COLOR)
        value = self._text.get(f"{format_number(strong)} N", _FONT_SIZE, TEXT_COLOR)
        width, height = _BAR_SIZE
        left = region.right - 24 - value.width - 8 - width
        middle = region.top - 26
        panel_left = left - title.width - 22

        group = self._group
        group.clear()
        group.add(Color(1, 1, 1, 0.88))
        group.add(
            RoundedRectangle(
                pos=(panel_left, middle - 16),
                size=(region.right - 12 - panel_left, 32),
                radius=[7],
            )
        )
        group.add(Color(0.72, 0.76, 0.82, 1))
        group.add(Rectangle(pos=(left - 1, middle - height / 2 - 1), size=(width + 2, height + 2)))
        group.add(Color(1, 1, 1, 1))
        group.add(
            Rectangle(texture=self._bar, pos=(left, middle - height / 2), size=(width, height))
        )
        add_text(group, title, left - 10 - title.width, middle)
        add_text(group, value, left + width + 8, middle)
