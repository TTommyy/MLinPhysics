import numpy as np

from physics_sim.core import Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.text import TEXT_COLOR, TextTextureCache, add_text
from physics_sim.ui.utils import format_number

AXIS_COLORS = {
    "X": (0.75, 0.22, 0.22, 1.0),
    "Y": (0.13, 0.52, 0.28, 1.0),
    "Z": (0.18, 0.36, 0.78, 1.0),
}
_VALUE_SIZE = 13
_AXIS_SIZE = 17


def _values(size: float, interval: float) -> list[float]:
    return [i * interval for i in range(int(size / interval + 1e-6) + 1)]


class GridLabels:
    """Coordinates along the axes, and the names of the axes in 3D."""

    def __init__(self, layers: Layers, text: TextTextureCache):
        self._group = layers.labels
        self._text = text

    def clear(self) -> None:
        self._group.clear()

    def draw(self, viewport: Viewport, interval: float) -> None:
        if viewport.dimensions == 3:
            self._draw_3d(viewport, interval)
        else:
            self._draw_2d(viewport, interval)

    def _add_value(
        self, value: float, x: float, y: float, anchor: float = 0.5,
        viewport: Viewport | None = None, backing: bool = False,
    ) -> None:  # fmt: skip
        """A number with its left (0), center (0.5) or right (1) edge at ``x``.

        With a viewport, it is moved inside that if it would be cut off.
        """
        texture = self._text.get(format_number(value), _VALUE_SIZE, TEXT_COLOR)
        left = round(x - texture.width * anchor)
        if viewport is not None:
            region = viewport.region
            left = max(region.left + 3, min(left, region.right - texture.width - 3))
            half = texture.height / 2
            y = max(region.bottom + half, min(y, region.top - half))
        add_text(self._group, texture, left, y, backing)

    def _add_axis_name(self, name: str, x: float, y: float) -> None:
        texture = self._text.get(name, _AXIS_SIZE, AXIS_COLORS[name], True)
        add_text(self._group, texture, x - texture.width * 0.5, y)

    def _draw_2d(self, viewport: Viewport, interval: float) -> None:
        # Labels go outside the simulation area if there is room, else just inside it
        width, height = viewport.bounds
        left, bottom = viewport.to_screen(np.zeros(2))
        room_below = bottom - viewport.region.bottom > 26
        room_left = left - viewport.region.left > 52
        for value in _values(width, interval):
            x = viewport.to_screen(np.array([value, 0.0]))[0]
            if room_below:
                self._add_value(value, x, bottom - 14, 0.5, viewport)
            elif 0 < value < width - 1e-6:
                self._add_value(value, x, bottom + 13, 0.5, viewport, backing=True)
        for value in _values(height, interval):
            y = viewport.to_screen(np.array([0.0, value]))[1]
            if room_left:
                self._add_value(value, left - 9, y, 1.0, viewport)
            elif 0 < value < height - 1e-6:
                self._add_value(value, left + 7, y, 0.0, viewport, backing=True)

    def _draw_3d(self, viewport: Viewport, interval: float) -> None:
        w, h, d = viewport.bounds
        viewer_x, viewer_y, _ = viewport.camera.towards_viewer
        near_x = w if viewer_x > 0 else 0.0
        near_y = h if viewer_y > 0 else 0.0
        self._draw_floor_edge(viewport, "X", w, interval, lambda x: (x, near_y, 0.0))
        self._draw_floor_edge(viewport, "Y", h, interval, lambda y: (near_x, y, 0.0))

        # Heights go on whichever outer upright edge is farther right on screen
        def on_screen(edge: tuple[float, float], z: float) -> np.ndarray:
            return viewport.to_screen(np.array([*edge, z]))

        edges = [(near_x, h - near_y), (w - near_x, near_y)]
        edge = max(edges, key=lambda e: on_screen(e, 0.0)[0])
        for value in _values(d, interval)[1:]:
            x, y = on_screen(edge, value)
            self._add_value(value, x + 10, y, 0.0)
        x, y = on_screen(edge, d / 2)
        self._add_axis_name("Z", x + 62, y)

    def _draw_floor_edge(
        self, viewport: Viewport, name: str, size: float, interval: float, to_world
    ) -> None:
        floor_center = viewport.to_screen(viewport.bounds * (0.5, 0.5, 0.0))
        middle = viewport.to_screen(np.array(to_world(size / 2)))
        outwards = middle - floor_center
        outwards /= max(np.hypot(*outwards), 1e-6)
        for value in _values(size, interval):
            x, y = viewport.to_screen(np.array(to_world(value))) + outwards * (24, 18)
            self._add_value(value, x, y)
        self._add_axis_name(name, *(middle + outwards * (58, 46)))
