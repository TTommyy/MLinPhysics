"""Force field as a map of its strength, with small arrows for the direction.

In 2D the strength colors the background. In 3D it fills the box, see ``_force_glass``.
"""

import numpy as np
from kivy.graphics import InstructionGroup
from kivy.graphics.texture import Texture

from ._force_arrows import ArrowMesh, place_arrows
from ._force_field import ForceField, lattice
from ._force_glass import GlassVolume
from ._quad_mesh import CORNERS, QuadMesh
from ._strength_colors import RAMP_GLSL, ramp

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


class HeatView:
    _ARROW_SPACING = {2: 84.0, 3: 125.0}  # pixels

    def __init__(self):
        self._texture = Texture.create(size=MAP_SAMPLES, colorfmt="rgba")
        self._texture.min_filter = self._texture.mag_filter = "nearest"
        self._map = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER, self._texture)
        self._glass = GlassVolume()
        self._arrows = ArrowMesh()
        self.below_grid = self._map.instructions
        self.above_grid = InstructionGroup()
        self.above_grid.add(self._glass.instructions)
        self.above_grid.add(self._arrows.instructions)

    @staticmethod
    def legend_colors(strengths: np.ndarray) -> np.ndarray:
        t = np.clip(strengths / 0.55, 0.0, 1.0)
        amount = 0.62 * t * t * (3.0 - 2.0 * t)
        return 1.0 + (ramp(0.8 * strengths) - 1.0) * amount[:, None]

    def clear(self) -> None:
        self._map.clear()
        self._glass.clear()
        self._arrows.clear()

    def glass_over(self, points: np.ndarray) -> np.ndarray | None:
        return self._glass.glass_over(points)

    def update(self, renderer, field: ForceField, now: float) -> None:
        if renderer.dimensions == 2:
            self._update_map(renderer, field)
        else:
            self._glass.update(renderer, field)
        self._update_arrows(renderer, field)

    def _update_map(self, renderer, field: ForceField) -> None:
        width, height = renderer.sim_bounds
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
        quad["position"] = renderer.to_screen(quad["place"] * renderer.sim_bounds)
        self._map.draw(quad)

    def _update_arrows(self, renderer, field: ForceField) -> None:
        spacing = self._ARROW_SPACING[renderer.dimensions] / renderer.pixels_per_unit
        points = lattice(renderer.sim_bounds, spacing)
        directions, strengths = field.directions_and_strengths(points)
        shown = strengths > 0.0
        if not shown.any():
            self._arrows.clear()
            return
        points, directions = points[shown], directions[shown]
        lengths = (0.28 + 0.12 * strengths[shown]) * spacing
        start, end, opacities, widths, order = place_arrows(
            renderer, points, directions, lengths, width=2.3
        )
        glass = self.glass_over(points)
        if glass is not None:
            opacities *= 1.0 - 0.8 * glass[order, 3]
        self._arrows.draw(start, end, np.full(len(points), -1.0), opacities, widths)
