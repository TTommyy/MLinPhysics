"""Which texture each kind of entity uses, and the texture maps themselves.

A map has four channels, each 0..1:
- shade: multiplies the entity's own color
- gloss: how far to blend towards white
- (unused)
- opacity
"""

import logging
import os
from dataclasses import dataclass, fields

import numpy as np

logger = logging.getLogger(__name__)

TEXTURE_STYLES = ("flat", "matte", "glossy", "glass")
DEFAULT_STYLE = "matte"
TEXTURE_ENV_VARS = {
    "ball": "MLINPHYSICS_BALL_TEXTURE",
    "rotating_ball": "MLINPHYSICS_ROTATING_BALL_TEXTURE",
    "circle": "MLINPHYSICS_CIRCLE_TEXTURE",
    "rectangle": "MLINPHYSICS_RECTANGLE_TEXTURE",
}

MAP_SIZE = 256
# Part of a tile map, on each side, that holds the edge and corners. The renderer
# keeps it the same width on screen whatever the size of the rectangle.
TILE_BORDER = 0.2


@dataclass(frozen=True)
class EntityTextures:
    """Texture style per kind of entity. Each also applies to its 3D counterpart."""

    ball: str = DEFAULT_STYLE
    rotating_ball: str = DEFAULT_STYLE
    circle: str = DEFAULT_STYLE
    rectangle: str = DEFAULT_STYLE

    def __post_init__(self):
        for field in fields(self):
            style = getattr(self, field.name)
            if style not in TEXTURE_STYLES:
                raise ValueError(
                    f"Unknown {field.name} texture {style!r}, "
                    f"expected one of: {', '.join(TEXTURE_STYLES)}"
                )

    @classmethod
    def from_env(cls) -> "EntityTextures":
        """Read the styles from the environment. Unknown ones are logged and ignored."""
        styles = {}
        for name, variable in TEXTURE_ENV_VARS.items():
            style = os.environ.get(variable, "").strip().lower()
            if style in TEXTURE_STYLES:
                styles[name] = style
            elif style:
                logger.warning(
                    "%s=%r isn't a texture, using %s. Available: %s",
                    variable, style, DEFAULT_STYLE, ", ".join(TEXTURE_STYLES),
                )  # fmt: skip
        return cls(**styles)


def _smoothstep(start: float, end: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - start) / (end - start), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normalized(*vector: float) -> np.ndarray:
    return np.array(vector) / np.linalg.norm(vector)


_LIGHT = _normalized(-0.45, 0.62, 0.64)
# Direction a surface must face to reflect the light straight at the viewer
_HIGHLIGHT = _normalized(*(_LIGHT + (0.0, 0.0, 1.0)))


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Pixel centers as x (right) and y (up), each -1..1."""
    axis = (np.arange(MAP_SIZE) + 0.5) / MAP_SIZE * 2.0 - 1.0
    return np.meshgrid(axis, axis)


def _pack(shade: np.ndarray, gloss: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    channels = np.broadcast_arrays(shade, gloss, 0.0, opacity)
    return np.clip(np.stack(channels, axis=-1), 0.0, 1.0)


def disc_map(style: str, static: bool) -> np.ndarray:
    """Map of a ball or, if ``static``, of a circle obstacle with its thicker rim.

    The disc touches the map's edges. Outside it, the rim color continues outwards.
    """
    # The margin around the disc lets neighboring pixels blend without a seam.
    x, y = (axis / DISC_FILL for axis in _grid())
    r = np.hypot(x, y)
    outside = np.maximum(r, 1.0)
    x, y, r = x / outside, y / outside, np.minimum(r, 1.0)
    z = np.sqrt(np.clip(1.0 - r * r, 0.0, 1.0))
    light = np.clip(x * _LIGHT[0] + y * _LIGHT[1] + z * _LIGHT[2], 0.0, 1.0)
    highlight = np.clip(
        x * _HIGHLIGHT[0] + y * _HIGHLIGHT[1] + z * _HIGHLIGHT[2], 0.0, 1.0
    )
    far_side = np.clip(-(x * _LIGHT[0] + y * _LIGHT[1]), 0.0, 1.0)
    rim_start = 0.84 if static else 0.915
    rim = _smoothstep(rim_start - 0.02, rim_start + 0.02, r)

    if style == "flat":
        shade = 1.0 - 0.16 * _smoothstep(0.90, 0.94, np.hypot(x + 0.16, y - 0.20))
        return _pack(shade + (0.50 - shade) * rim, 0.0, 1.0)
    if style == "matte":
        shade = (0.60 + 0.42 * light) * (1.0 - 0.30 * _smoothstep(0.80, 1.0, r))
        gloss = 0.16 * highlight**6
        rim_shade, opacity = 0.42, 1.0
    elif style == "glossy":
        shade = 0.38 + 0.66 * light + 0.16 * _smoothstep(0.75, 1.0, r) * far_side
        shade *= 1.0 - 0.45 * _smoothstep(0.93, 1.0, r)
        gloss = 0.85 * _smoothstep(0.965, 0.992, highlight) + 0.22 * highlight**10
        rim_shade, opacity = 0.30, 1.0
    else:
        shade = 0.80 + 0.20 * light - 0.35 * _smoothstep(0.90, 1.0, r)
        gloss = 0.80 * _smoothstep(0.972, 0.994, highlight)
        gloss = gloss + 0.28 * _smoothstep(0.62, 0.90, r) * far_side
        rim_shade = 0.45
        opacity = 0.30 + 0.62 * r**3 + (0.25 if static else 0.0)
    if static:
        shade = shade + (rim_shade - shade) * rim
        opacity = np.maximum(opacity, rim * 0.95)
    return _pack(shade, gloss, opacity)


# Part of a disc map's width that the disc covers
DISC_FILL = 0.8


def tile_map(style: str) -> np.ndarray:
    """Map of a rectangle or box face, with an edge ``TILE_BORDER`` wide."""
    x, y = _grid()
    border = 2.0 * TILE_BORDER
    # Distance inside the edge of a rounded square, 1 at the end of the border
    corner = border * 0.5
    dx, dy = np.abs(x) - (1.0 - corner), np.abs(y) - (1.0 - corner)
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = (corner - outside - np.minimum(np.maximum(dx, dy), 0.0)) / border
    height = (y + 1.0) / 2.0

    if style == "flat":
        return _pack(1.0 - 0.50 * (1.0 - _smoothstep(0.20, 0.28, inside)), 0.0, 1.0)
    if style == "matte":
        shade = (0.84 + 0.14 * height) * (1.0 - 0.14 * (1.0 - _smoothstep(0.0, 0.8, inside)))
        shade *= 1.0 - 0.38 * (1.0 - _smoothstep(0.12, 0.26, inside))
        return _pack(shade, 0.10 * _smoothstep(0.2, 1.0, height), 1.0)
    if style == "glossy":
        shade = (0.66 + 0.32 * height) * (1.0 - 0.5 * (1.0 - _smoothstep(0.08, 0.24, inside)))
        gloss = 0.26 * _smoothstep(0.35, 1.0, height) * _smoothstep(0.24, 0.40, inside)
        return _pack(shade, gloss, 1.0)
    edge = 1.0 - _smoothstep(0.12, 0.28, inside)
    opacity = 0.40 + 0.55 * (1.0 - _smoothstep(0.0, 0.8, inside))
    gloss = 0.28 * _smoothstep(0.24, 0.36, inside) * (1.0 - _smoothstep(0.4, 0.6, inside))
    return _pack(0.9 - 0.30 * edge, gloss * height, opacity)
