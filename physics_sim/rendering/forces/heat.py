import numpy as np
from kivy.graphics.texture import Texture

from physics_sim.core import ForceField, Viewport, lattice
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import CORNERS, QuadMesh
from physics_sim.rendering.shared.strength_colors import RAMP_GLSL, ramp
from physics_sim.rendering.shared.text import TextTextureCache

from .arrow_mesh import ArrowMesh, place_arrows
from .base import KivyForceRenderer
from .glass import GlassVolume

_ARROW_SPACING = {2: 84.0, 3: 125.0}  # pixels

MAP_SAMPLES = (96, 48)
# Strength stored as the texture's highest value, above 1 so that the edge of the
# strongest area is as smooth as the rest
MAX_STRENGTH = 2.0

_FIELDS = [("position", 2), ("place", 2)]
_VERTEX_SHADER = """
$HEADER$
attribute vec2 vPlace;
varying vec2 place;

void main() {
    place = vPlace;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""
_FRAGMENT_SHADER = """
#ifdef GL_ES
#extension GL_OES_standard_derivatives : enable
#endif
$HEADER$
varying vec2 place;
""" + RAMP_GLSL + """
const vec2 SAMPLES = vec2(@NX@, @NY@);

// Strengths have 16 bits in two channels, so they are blended here and not by the GPU
float stored(vec2 cell) {
    vec2 at = (clamp(cell, vec2(0.0), SAMPLES - 1.0) + 0.5) / SAMPLES;
    vec2 bytes = texture2D(texture0, at).rg * 255.0;
    return (bytes.r * 256.0 + bytes.g) / 65535.0;
}

void main() {
    vec2 at = place * SAMPLES - 0.5;
    vec2 cell = floor(at);
    vec2 part = at - cell;
    float low = mix(stored(cell), stored(cell + vec2(1.0, 0.0)), part.x);
    float high = mix(stored(cell + vec2(0.0, 1.0)), stored(cell + vec2(1.0, 1.0)), part.x);
    float strength = min(mix(low, high, part.y) * @MAX_STRENGTH@, 1.0);

    vec3 color = mix(vec3(1.0), ramp(0.8 * strength), 0.62 * smoothstep(0.0, 0.55, strength));
    // Contour lines at every tenth, left out where they would merge
    float level = strength * 10.0;
    float per_pixel = fwidth(level);
    float from_line = abs(fract(level - 0.5) - 0.5) / max(per_pixel, 1e-5);
    float line = clamp(1.2 - from_line, 0.0, 1.0) * (1.0 - smoothstep(0.15, 0.6, per_pixel));
    gl_FragColor = vec4(mix(color, vec3(0.04, 0.16, 0.36), 0.3 * line), 1.0);
}
""".replace("@NX@", str(float(MAP_SAMPLES[0]))).replace(
    "@NY@", str(float(MAP_SAMPLES[1]))
).replace("@MAX_STRENGTH@", str(MAX_STRENGTH))


class HeatForces(KivyForceRenderer):
    """A map of the strength, with small arrows for the direction.

    In 2D the strength colors the background. In 3D it fills the box with glass.
    """

    @classmethod
    def get_name(cls) -> str:
        return "heat"

    @classmethod
    def get_legend_colors(cls, strengths: np.ndarray) -> np.ndarray:
        # Same as in the fragment shader
        t = np.clip(strengths / 0.55, 0.0, 1.0)
        amount = 0.62 * t * t * (3.0 - 2.0 * t)
        return 1.0 + (ramp(0.8 * strengths) - 1.0) * amount[:, None]

    def __init__(self, layers: Layers, text: TextTextureCache):
        super().__init__(layers, text)
        self._texture = Texture.create(size=MAP_SAMPLES, colorfmt="rgba")
        self._texture.min_filter = self._texture.mag_filter = "nearest"
        self._map = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER, self._texture)
        self._glass = GlassVolume()
        self._arrows = ArrowMesh()
        layers.field_below_grid.add(self._map.instructions)
        layers.field.add(self._glass.instructions)
        layers.field.add(self._arrows.instructions)

    def clear_field(self) -> None:
        self._map.clear()
        self._glass.clear()
        self._arrows.clear()

    def tint_at(self, points: np.ndarray) -> np.ndarray | None:
        return self._glass.tint_at(points)

    def draw_field(self, viewport: Viewport, field: ForceField, time: float) -> None:
        if viewport.dimensions == 2:
            self._update_map(viewport, field)
        else:
            self._glass.update(viewport, field)
        self._update_arrows(viewport, field)

    def _update_map(self, viewport: Viewport, field: ForceField) -> None:
        width, height = viewport.bounds
        columns, rows = MAP_SAMPLES
        x, y = np.meshgrid(
            (np.arange(columns) + 0.5) * width / columns,
            (np.arange(rows) + 0.5) * height / rows,
        )
        magnitudes = np.linalg.norm(
            field.vectors(np.column_stack([x.ravel(), y.ravel()])), axis=1
        )
        strengths = np.minimum(field.strength(magnitudes) / MAX_STRENGTH, 1.0)
        stored = np.round(strengths * 65535.0).astype(np.uint16)
        pixels = np.zeros((len(stored), 4), dtype=np.uint8)
        pixels[:, 0] = stored >> 8
        pixels[:, 1] = stored & 255
        self._texture.blit_buffer(pixels.tobytes(), colorfmt="rgba", bufferfmt="ubyte")

        quad = self._map.new_quads(1)
        quad["place"] = (CORNERS + 1.0) / 2.0
        quad["position"] = viewport.to_screen(quad["place"] * viewport.bounds)
        self._map.draw(quad)

    def _update_arrows(self, viewport: Viewport, field: ForceField) -> None:
        spacing = _ARROW_SPACING[viewport.dimensions] / viewport.pixels_per_unit
        points = lattice(viewport.bounds, spacing)
        directions, strengths = field.directions_and_strengths(points)
        shown = strengths > 0.0
        if not shown.any():
            self._arrows.clear()
            return
        points, directions = points[shown], directions[shown]
        lengths = (0.28 + 0.12 * strengths[shown]) * spacing
        start, end, opacities, widths, order = place_arrows(
            viewport, points, directions, lengths, width=2.3
        )
        tint = self.tint_at(points)
        if tint is not None:
            opacities *= 1.0 - 0.8 * tint[order, 3]
        self._arrows.draw(start, end, np.full(len(points), -1.0), opacities, widths)
