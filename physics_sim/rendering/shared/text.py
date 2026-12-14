from kivy.core.text import Label as CoreLabel
from kivy.graphics import Color, InstructionGroup, Rectangle
from kivy.graphics.texture import Texture
from kivy.graphics.vertex_instructions import RoundedRectangle

TEXT_COLOR = (0.32, 0.35, 0.41, 1.0)


class TextTextureCache:
    """Caches Kivy text textures keyed by text + style."""

    def __init__(self, max_items: int = 512):
        self._cache: dict[tuple, Texture] = {}
        self._max_items = max_items

    def get(
        self,
        text: str,
        font_size: float = 11,
        color: tuple[float, float, float, float] = (0, 0, 0, 1),
        bold: bool = False,
    ) -> Texture:
        key = (text, float(font_size), tuple(color), bool(bold))
        texture = self._cache.get(key)
        if texture is None:
            if len(self._cache) >= self._max_items:
                self._cache.clear()
            label = CoreLabel(text=text, font_size=font_size, color=color, bold=bold)
            label.refresh()
            texture = label.texture
            self._cache[key] = texture
        return texture


def add_text(
    group: InstructionGroup, texture: Texture, left: float, middle: float, backing: bool = False
) -> None:
    """Draw text from ``TextTextureCache``, with a light background if ``backing``."""
    left, bottom = round(left), round(middle - texture.height / 2)
    if backing:
        group.add(Color(1, 1, 1, 0.82))
        group.add(
            RoundedRectangle(
                pos=(left - 3, bottom), size=(texture.width + 6, texture.height), radius=[4]
            )
        )
    group.add(Color(1, 1, 1, 1))
    group.add(Rectangle(texture=texture, size=texture.size, pos=(left, bottom)))
