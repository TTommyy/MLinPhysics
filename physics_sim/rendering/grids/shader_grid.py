"""Grid lines drawn by a shader, so they stay sharp at any angle."""

import math
from abc import abstractmethod

import numpy as np

from physics_sim.core import GridRenderer, Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import QuadMesh
from physics_sim.rendering.shared.text import TextTextureCache

from .labels import GridLabels

_TARGET_PIXELS = 50  # between lines
_LABEL_INTERVAL = 2  # in lines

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
uniform float visible;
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

float border() {
    vec2 pixel = fwidth(place);
    vec2 from_edge = min(abs(place), abs(place - extent)) / pixel;
    vec2 covered = clamp(1.4 - from_edge, 0.0, 1.0);
    bvec2 low = greaterThan(place, -pixel);
    bvec2 high = lessThan(place, extent + pixel);
    return max(low.y && high.y ? covered.x : 0.0, low.x && high.x ? covered.y : 0.0);
}

@PAINT_GRID@

void main() {
    bool inside = all(greaterThanEqual(place, vec2(0.0))) && all(lessThanEqual(place, extent));
    float strength = inside ? 1.0 : 0.45;
    vec4 color = fill;
    if (visible > 0.5) paint_grid(color, strength);
    paint(color, 0.55 * border());
    gl_FragColor = color;
}
"""
_FLOOR_FILL = (0.992, 0.994, 0.998, 1.0)
_WALL_FILL = (0.965, 0.970, 0.980, 1.0)


def grid_spacing(viewport: Viewport) -> float:
    """Round spacing (1, 2 or 5 times a power of 10) that fits the zoom level, at least 1."""
    ideal_spacing = _TARGET_PIXELS / max(viewport.pixels_per_unit, 1e-9)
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
    return max(factor * magnitude, 1.0)


class ShaderGrid(GridRenderer):
    """A grid on the simulation area in 2D, or on the floor and far walls in 3D.

    Each style is a subclass that says how the surfaces are painted.
    """

    @classmethod
    @abstractmethod
    def get_pattern_shader(cls) -> str:
        """GLSL that defines ``void paint_grid(inout vec4 color, float strength)``.

        It can use ``place`` (coordinates on the surface), ``spacing``, ``paint`` and
        ``lines``. The strength is lower outside the simulation area.
        """

    def __init__(self, layers: Layers, text: TextTextureCache):
        fragment_shader = _FRAGMENT_SHADER.replace("@PAINT_GRID@", self.get_pattern_shader())
        self._mesh = QuadMesh(_FIELDS, _VERTEX_SHADER, fragment_shader)
        layers.grid.add(self._mesh.instructions)
        self._labels = GridLabels(layers, text)
        self._drawn: tuple[int, bool] | None = None

    def clear(self) -> None:
        self._mesh.clear()
        self._labels.clear()
        self._drawn = None

    def render(self, viewport: Viewport, visible: bool) -> None:
        if self._drawn == (viewport.revision, visible):
            return
        self._drawn = (viewport.revision, visible)

        spacing = grid_spacing(viewport)
        self._mesh.set_uniforms(visible=float(visible), spacing=spacing)
        in_3d = viewport.dimensions == 3
        self._mesh.draw(self._surfaces_3d(viewport) if in_3d else self._surface_2d(viewport))
        self._labels.clear()
        if visible:
            self._labels.draw(viewport, spacing * _LABEL_INTERVAL)

    def _surface_2d(self, viewport: Viewport) -> np.ndarray:
        region = viewport.region
        corners = np.array([
            (region.left, region.bottom), (region.right, region.bottom),
            (region.right, region.top), (region.left, region.top),
        ], dtype=np.float64)  # fmt: skip
        quad = self._mesh.new_quads(1)
        quad["projected"][0, :, :2] = corners
        quad["projected"][0, :, 2] = 1.0
        quad["place"][0] = [viewport.to_physics(x, y) for x, y in corners]
        quad["extent"] = viewport.bounds
        return quad

    def _surfaces_3d(self, viewport: Viewport) -> np.ndarray:
        """The floor and the two walls on the far side of the box."""
        w, h, d = viewport.bounds
        viewer_x, viewer_y, _ = viewport.camera.towards_viewer
        far_x = 0.0 if viewer_x > 0 else w
        far_y = 0.0 if viewer_y > 0 else h
        unit = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float64)
        surfaces = [
            (unit * (h, d), lambda a, b: (far_x, a, b), (h, d), _WALL_FILL),
            (unit * (w, d), lambda a, b: (a, far_y, b), (w, d), _WALL_FILL),
            (unit * (w, h), lambda a, b: (a, b, 0.0), (w, h), _FLOOR_FILL),
        ]
        quads = self._mesh.new_quads(len(surfaces))
        for quad, (places, to_world, extent, fill) in zip(quads, surfaces):
            projected = viewport.project(np.array([to_world(*p) for p in places]))
            quad["projected"][:, :2] = projected[:, :2]
            quad["projected"][:, 2] = 1.0 / projected[:, 3]
            quad["place"] = places
            quad["extent"] = extent
            quad["fill"] = fill
        return quads
