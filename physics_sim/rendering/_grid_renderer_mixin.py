"""Coordinate grid: lines drawn by a shader, so they stay sharp at any angle."""

import math

import numpy as np
from kivy.graphics import Color, InstructionGroup, Rectangle
from kivy.graphics.vertex_instructions import RoundedRectangle

from physics_sim.ui.utils import format_number
from physics_sim.view_styles import GRID_STYLES

from ._quad_mesh import QuadMesh

LABEL_COLOR = (0.32, 0.35, 0.41, 1.0)
AXIS_COLORS = {
    "X": (0.75, 0.22, 0.22, 1.0),
    "Y": (0.13, 0.52, 0.28, 1.0),
    "Z": (0.18, 0.36, 0.78, 1.0),
}

_FIELDS = [
    ("projected", 3),  # screen x and y, and 1 / perspective factor
    ("place", 2),  # coordinates on the surface
    ("extent", 2),  # size of the surface
    ("fill", 4),
]
_VERTEX_SHADER = """
$HEADER$
attribute vec3 vProjected;
attribute vec2 vPlace;
attribute vec2 vExtent;
attribute vec4 vFill;
varying vec2 place;
varying vec2 extent;
varying vec4 fill;

void main() {
    place = vPlace;
    extent = vExtent;
    fill = vFill;
    // Scaling by the depth makes the GPU apply perspective to ``place``
    vec4 position = vec4(vProjected.xy, 0.0, 1.0);
    gl_Position = projection_mat * modelview_mat * position * vProjected.z;
}
"""
_FRAGMENT_SHADER = """
#ifdef GL_ES
#extension GL_OES_standard_derivatives : enable
#endif
$HEADER$
varying vec2 place;
varying vec2 extent;
varying vec4 fill;
uniform float style;  // 0 ruled, 1 dots, 2 minimal, negative for no grid
uniform float spacing;

const vec3 INK = vec3(0.30, 0.36, 0.46);

void paint(inout vec4 color, float amount) {
    float opacity = amount + color.a * (1.0 - amount);
    vec3 blended = INK * amount + color.rgb * color.a * (1.0 - amount);
    color = vec4(blended / max(opacity, 1e-4), opacity);
}

// Coverage of lines ``gap`` apart and ``width`` pixels wide
float lines(float gap, float width) {
    vec2 at = place / gap;
    vec2 per_pixel = fwidth(at);
    vec2 distance = abs(fract(at - 0.5) - 0.5) / per_pixel;
    vec2 covered = clamp(0.5 * width + 0.5 - distance, 0.0, 1.0);
    covered *= clamp(1.3 - 3.0 * per_pixel, 0.0, 1.0);  // fade before they merge
    return max(covered.x, covered.y);
}

float dots() {
    vec2 at = place / spacing;
    vec2 per_pixel = fwidth(at);
    vec2 offset = (fract(at - 0.5) - 0.5) / per_pixel;
    vec2 from_major = 2.0 * abs(fract(0.5 * at - 0.5) - 0.5);
    float major = step(max(from_major.x, from_major.y), 0.5);
    float covered = clamp(mix(1.1, 1.9, major) - length(offset) + 0.5, 0.0, 1.0);
    float fade = clamp(1.4 - 5.0 * max(per_pixel.x, per_pixel.y), 0.0, 1.0);
    return covered * mix(0.45, 0.70, major) * fade;
}

float border() {
    vec2 pixel = fwidth(place);
    vec2 from_edge = min(abs(place), abs(place - extent)) / pixel;
    vec2 covered = clamp(1.4 - from_edge, 0.0, 1.0);
    bvec2 low = greaterThan(place, -pixel);
    bvec2 high = lessThan(place, extent + pixel);
    return max(low.y && high.y ? covered.x : 0.0, low.x && high.x ? covered.y : 0.0);
}

void main() {
    bool inside = all(greaterThanEqual(place, vec2(0.0))) && all(lessThanEqual(place, extent));
    float strength = inside ? 1.0 : 0.45;
    vec4 color = fill;
    if (style > 1.5) {
        paint(color, strength * 0.10 * lines(spacing, 1.0));
        paint(color, strength * 0.16 * lines(2.0 * spacing, 1.0));
    } else if (style > 0.5) {
        paint(color, strength * dots());
    } else if (style > -0.5) {
        paint(color, strength * 0.09 * lines(0.5 * spacing, 1.0));
        paint(color, strength * 0.17 * lines(spacing, 1.0));
        paint(color, strength * 0.24 * lines(2.0 * spacing, 1.5));
    }
    paint(color, 0.55 * border());
    gl_FragColor = color;
}
"""
_FLOOR_FILL = (0.992, 0.994, 0.998, 1.0)
_WALL_FILL = (0.965, 0.970, 0.980, 1.0)


class GridRendererMixin:
    """Mixin for rendering coordinate grid and axis labels in 2D and 3D."""

    _GRID_TARGET_PIXELS: int = 50
    _LABEL_INTERVAL: int = 2  # in grid lines
    _LABEL_FONT_SIZE: float = 13

    grid_group: InstructionGroup
    labels_group: InstructionGroup

    def _init_grid_renderer(self, style: str) -> None:
        self._grid_style = float(GRID_STYLES.index(style))
        self._grid_mesh = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER)
        self.grid_group.add(self._grid_mesh.instructions)
        self._grid_cache_key: tuple | None = None

    def invalidate_grid(self) -> None:
        """Force the grid to be rebuilt."""
        self._grid_cache_key = None

    def clear_grid(self) -> None:
        self._grid_mesh.clear()
        self.labels_group.clear()
        self.invalidate_grid()

    def render_grid(self, base_spacing: int = 1) -> None:
        """Render the grid with labels. Only does work after something changed."""
        region = self.region
        if region.width <= 0 or region.height <= 0:
            return
        key = (
            self.dimensions, self.show_grid, base_spacing,
            region.left, region.right, region.bottom, region.top,
            self.sim_width, self.sim_height, self.sim_depth,
            self.pixels_per_unit, self.camera_azimuth, self.camera_elevation,
        )  # fmt: skip
        if key == self._grid_cache_key:
            return
        self._grid_cache_key = key

        spacing = self._calculate_grid_spacing(base_spacing)
        self._grid_mesh.set_uniforms(
            style=self._grid_style if self.show_grid else -1.0, spacing=spacing
        )
        self.labels_group.clear()
        if self.dimensions == 3:
            self._grid_mesh.draw(self._surfaces_3d())
            if self.show_grid:
                self._add_labels_3d(spacing * self._LABEL_INTERVAL)
        else:
            self._grid_mesh.draw(self._surface_2d())
            if self.show_grid:
                self._add_labels_2d(spacing * self._LABEL_INTERVAL)

    def _calculate_grid_spacing(self, base_spacing: float) -> float:
        """Round spacing (1, 2 or 5 times a power of 10) that fits the zoom level."""
        ideal_spacing = self._GRID_TARGET_PIXELS / max(self.pixels_per_unit, 1e-9)
        magnitude = 10 ** math.floor(math.log10(ideal_spacing))
        normalized = ideal_spacing / magnitude
        if normalized < 1.5:
            factor = 1
        elif normalized < 3.5:
            factor = 2
        elif normalized < 7.5:
            factor = 5
        else:
            factor = 10
        return max(factor * magnitude, base_spacing)

    # ------------------------------------------------------------------ surfaces
    def _surface_2d(self) -> np.ndarray:
        region = self.region
        corners = np.array([
            (region.left, region.bottom), (region.right, region.bottom),
            (region.right, region.top), (region.left, region.top),
        ], dtype=np.float64)  # fmt: skip
        quad = self._grid_mesh.new_quads(1)
        quad["projected"][0, :, :2] = corners
        quad["projected"][0, :, 2] = 1.0
        quad["place"][0, :, 0] = self.screen_to_physics_x(corners[:, 0])
        quad["place"][0, :, 1] = self.screen_to_physics_y(corners[:, 1])
        quad["extent"] = (self.sim_width, self.sim_height)
        return quad

    def _surfaces_3d(self) -> np.ndarray:
        """The floor and the two walls on the far side of the box."""
        w, h, d = self.sim_width, self.sim_height, self.sim_depth
        far_x = 0.0 if self._cam_dir[0] > 0 else w
        far_y = 0.0 if self._cam_dir[1] > 0 else h
        unit = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float64)
        surfaces = [
            (unit * (h, d), lambda a, b: (far_x, a, b), (h, d), _WALL_FILL),
            (unit * (w, d), lambda a, b: (a, far_y, b), (w, d), _WALL_FILL),
            (unit * (w, h), lambda a, b: (a, b, 0.0), (w, h), _FLOOR_FILL),
        ]
        quads = self._grid_mesh.new_quads(len(surfaces))
        for quad, (places, to_world, extent, fill) in zip(quads, surfaces):
            projected = self.project_points_3d(np.array([to_world(*p) for p in places]))
            quad["projected"][:, :2] = projected[:, :2]
            quad["projected"][:, 2] = 1.0 / projected[:, 3]
            quad["place"] = places
            quad["extent"] = extent
            quad["fill"] = fill
        return quads

    # ------------------------------------------------------------------ labels
    def _add_label(
        self,
        text: str,
        x: float,
        y: float,
        anchor_x: float = 0.5,
        size: float | None = None,
        color: tuple[float, float, float, float] = LABEL_COLOR,
        bold: bool = False,
        backing: bool = False,
    ) -> None:
        """Text with its left (0), center (0.5) or right (1) edge at ``x``."""
        texture = self._text_cache.get(text, size or self._LABEL_FONT_SIZE, color, bold)
        left = round(x - texture.width * anchor_x)
        if self.dimensions == 2:
            rightmost = self.region.right - texture.width - 3
            left = max(self.region.left + 3, min(left, rightmost))
        bottom = round(y - texture.height / 2)
        if backing:
            self.labels_group.add(Color(1, 1, 1, 0.82))
            self.labels_group.add(
                RoundedRectangle(
                    pos=(left - 3, bottom), size=(texture.width + 6, texture.height), radius=[4]
                )
            )
        self.labels_group.add(Color(1, 1, 1, 1))
        self.labels_group.add(
            Rectangle(texture=texture, size=texture.size, pos=(left, bottom))
        )

    @staticmethod
    def _label_values(size: float, interval: float) -> list[float]:
        return [i * interval for i in range(int(size / interval + 1e-6) + 1)]

    def _add_labels_2d(self, interval: float) -> None:
        # Labels go outside the simulation area if there is room, else just inside it
        left, bottom = self.physics_to_screen_x(0.0), self.physics_to_screen_y(0.0)
        room_below = bottom - self.region.bottom > 26
        room_left = left - self.region.left > 52
        for x in self._label_values(self.sim_width, interval):
            if room_below:
                self._add_label(format_number(x), self.physics_to_screen_x(x), bottom - 14)
            elif x > 0 and x < self.sim_width - 1e-6:
                self._add_label(
                    format_number(x), self.physics_to_screen_x(x), bottom + 13, backing=True
                )
        for y in self._label_values(self.sim_height, interval):
            if room_left:
                self._add_label(format_number(y), left - 9, self.physics_to_screen_y(y), 1.0)
            elif y > 0 and y < self.sim_height - 1e-6:
                self._add_label(
                    format_number(y), left + 7, self.physics_to_screen_y(y), 0.0, backing=True
                )

    def _add_labels_3d(self, interval: float) -> None:
        w, h, d = self.sim_width, self.sim_height, self.sim_depth
        near_x = w if self._cam_dir[0] > 0 else 0.0
        near_y = h if self._cam_dir[1] > 0 else 0.0
        self._label_floor_edge("X", w, interval, lambda x: (x, near_y, 0.0))
        self._label_floor_edge("Y", h, interval, lambda y: (near_x, y, 0.0))

        # Heights go on whichever outer upright edge is farther right on screen
        edges = [(near_x, h - near_y), (w - near_x, near_y)]
        edge = max(edges, key=lambda e: self.project_3d(*e, 0.0)[0])
        for z in self._label_values(d, interval)[1:]:
            x, y = self.project_3d(*edge, z)[:2]
            self._add_label(format_number(z), x + 10, y, 0.0)
        x, y = self.project_3d(*edge, d / 2)[:2]
        self._add_label("Z", x + 62, y, size=17, color=AXIS_COLORS["Z"], bold=True)

    def _label_floor_edge(self, name: str, size: float, interval: float, to_world) -> None:
        floor_center = self.project_3d(self.sim_width / 2, self.sim_height / 2, 0.0)[:2]
        middle = np.array(self.project_3d(*to_world(size / 2))[:2])
        outwards = middle - floor_center
        outwards /= max(np.hypot(*outwards), 1e-6)
        for value in self._label_values(size, interval):
            x, y = np.array(self.project_3d(*to_world(value))[:2]) + outwards * (24, 18)
            self._add_label(format_number(value), x, y)
        x, y = middle + outwards * (58, 46)
        self._add_label(name, x, y, size=17, color=AXIS_COLORS[name], bold=True)
