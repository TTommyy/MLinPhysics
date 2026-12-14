import time
from collections.abc import Callable
from typing import Any

import numpy as np
from kivy.graphics import Color, InstructionGroup, Rectangle
from kivy.graphics.texture import Texture
from kivy.graphics.vertex_instructions import RoundedRectangle

from physics_sim.ui.utils import color_to_rgba, format_number, format_numbers_in_text

from ._force_arrows import ArrowsView
from ._force_field import FieldSampler, ForceField, lattice
from ._force_flow import FlowView
from ._force_heat import HeatView
from ._grid_renderer_mixin import LABEL_COLOR
from ._quad_mesh import CORNERS, QuadMesh

_VIEWS = {"flow": FlowView, "arrows": ArrowsView, "heat": HeatView}

_RING_FIELDS = [
    ("position", 2),
    ("local", 2),  # pixels from the center
    ("ring", 2),  # radius in pixels, number of dashes or 0
    ("tint", 4),
]
_RING_VERTEX_SHADER = """
$HEADER$
attribute vec2 vLocal;
attribute vec2 vRing;
attribute vec4 vTint;
varying vec2 local;
varying vec2 ring;
varying vec4 tint;

void main() {
    local = vLocal;
    ring = vRing;
    tint = vTint;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""
_RING_FRAGMENT_SHADER = """
$HEADER$
varying vec2 local;
varying vec2 ring;
varying vec4 tint;

void main() {
    float from_ring = abs(length(local) - ring.x);
    if (ring.y > 0.5) {
        float turn = atan(local.y, local.x) / 6.2831853;
        float dash_length = 6.2831853 * ring.x / ring.y;
        float past_dash = (abs(fract(turn * ring.y) - 0.5) - 0.28) * dash_length;
        from_ring = length(vec2(from_ring, max(past_dash, 0.0)));
    }
    float inner = clamp(1.3 - from_ring + 0.5, 0.0, 1.0);
    float edge = clamp(2.8 - from_ring + 0.5, 0.0, 1.0);
    gl_FragColor = vec4(mix(vec3(1.0), tint.rgb, inner), max(inner, 0.7 * edge) * tint.a);
}
"""


class ForcesRendererMixin:
    """Mixin for rendering the force field, force markers and the strength legend."""

    _REFERENCE_SPACING = {2: 62.0, 3: 100.0}  # pixels
    _LEGEND_SIZE = (150, 8)

    below_grid_group: InstructionGroup
    forces_group: InstructionGroup
    legend_group: InstructionGroup

    def _init_forces_renderer(self, style: str) -> None:
        self.force_view = _VIEWS[style]()
        self.force_clock: Callable[[], float] = time.perf_counter
        self._rings = QuadMesh(_RING_FIELDS, _RING_VERTEX_SHADER, _RING_FRAGMENT_SHADER)
        self._marker_texts = InstructionGroup()
        self.below_grid_group.add(self.force_view.below_grid)
        for group in (self.force_view.above_grid, self._rings.instructions, self._marker_texts):
            self.forces_group.add(group)
        self._legend_texture = self._create_legend_texture()
        self._legend_key: tuple | None = None

    def clear_forces(self) -> None:
        self.force_view.clear()
        self._rings.clear()
        self._marker_texts.clear()
        self._clear_legend()

    def render_force_field(self, sample: FieldSampler | None) -> None:
        """Show the field that ``sample`` returns right now, if forces are switched on."""
        if not self.show_forces or sample is None or min(self.region.width, self.region.height) <= 0:
            self.clear_forces()
            return
        spacing = self._REFERENCE_SPACING[self.dimensions] / self.pixels_per_unit
        field = ForceField(sample, lattice(self.sim_bounds, spacing))
        if field.strong > 0.0:
            self.force_view.update(self, field, self.force_clock())
            self._draw_legend(field.strong)
        else:
            self.force_view.clear()
            self._clear_legend()
        self._draw_markers(field.overlays)

    # ------------------------------------------------------------------ markers
    def _draw_markers(self, markers: list[dict[str, Any]]) -> None:
        circles = [m for m in markers if m.get("kind") in ("circle", "dashed_circle")]
        texts = [m for m in markers if m.get("kind") == "text"]
        centers, scales = self._place_markers(circles)
        radii = np.array([float(m["radius"]) for m in circles]) * scales
        radii = np.maximum(radii, 2.0)

        quads = self._rings.new_quads(len(circles))
        if circles:
            quads["local"] = CORNERS * (radii + 4.0)[:, None, None]
            quads["position"] = centers[:, None] + quads["local"]
            dashes = np.where([m["kind"] == "dashed_circle" for m in circles], 32.0, 0.0)
            quads["ring"] = np.column_stack([radii, dashes])[:, None]
            tints = [color_to_rgba(m.get("color", (80, 80, 80))) for m in circles]
            quads["tint"] = np.array(tints)[:, None]
        self._rings.draw(quads)

        self._marker_texts.clear()
        for text, (x, y) in zip(texts, self._place_markers(texts)[0]):
            # A text belongs to the circle at the same place, so put it beside that
            same_place = [
                radius
                for circle, radius in zip(circles, radii)
                if np.array_equal(circle["position"], text["position"])
            ]
            texture = self._text_cache.get(
                format_numbers_in_text(str(text.get("text", ""))),
                float(text.get("size", 10)) + 3,
                color_to_rgba(text.get("color", (30, 30, 30))),
                True,
            )
            left = round(x + max(same_place, default=0.0) + 8)
            bottom = round(y - texture.height / 2)
            self._marker_texts.add(Color(1, 1, 1, 0.82))
            self._marker_texts.add(
                RoundedRectangle(
                    pos=(left - 3, bottom), size=(texture.width + 6, texture.height), radius=[4]
                )
            )
            self._marker_texts.add(Color(1, 1, 1, 1))
            self._marker_texts.add(
                Rectangle(texture=texture, size=texture.size, pos=(left, bottom))
            )

    def _place_markers(self, markers: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Screen centers and pixels per unit of length at each marker."""
        if not markers:
            return np.zeros((0, 2)), np.zeros(0)
        positions = np.array([m["position"] for m in markers], dtype=np.float64)
        if self.dimensions == 2:
            return self.to_screen(positions[:, :2]), np.full(len(markers), self.scale)
        projected = self.project_points_3d(positions)
        return projected[:, :2], projected[:, 3] * self._scale_3d

    # ------------------------------------------------------------------ legend
    def _create_legend_texture(self) -> Texture:
        colors = self.force_view.legend_colors(np.linspace(0.0, 1.0, 64))
        texture = Texture.create(size=(64, 1), colorfmt="rgb")
        texture.blit_buffer(
            np.round(colors * 255.0).astype(np.uint8).tobytes(), colorfmt="rgb", bufferfmt="ubyte"
        )
        return texture

    def _clear_legend(self) -> None:
        if self._legend_key is not None:
            self.legend_group.clear()
            self._legend_key = None

    def _draw_legend(self, strong: float) -> None:
        """A color bar from no force to ``strong``, in the upper right corner."""
        key = (format_number(strong), self.region.right, self.region.top)
        if key == self._legend_key:
            return
        self._legend_key = key
        title = self._text_cache.get("Force on 1 kg", 13, LABEL_COLOR)
        value = self._text_cache.get(f"{format_number(strong)} N", 13, LABEL_COLOR)
        width, height = self._LEGEND_SIZE
        left = self.region.right - 24 - value.width - 8 - width
        middle = self.region.top - 26

        group = self.legend_group
        group.clear()
        group.add(Color(1, 1, 1, 0.88))
        panel_left = left - title.width - 22
        group.add(
            RoundedRectangle(
                pos=(panel_left, middle - 16),
                size=(self.region.right - 12 - panel_left, 32),
                radius=[7],
            )
        )
        group.add(Color(0.72, 0.76, 0.82, 1))
        group.add(Rectangle(pos=(left - 1, middle - height / 2 - 1), size=(width + 2, height + 2)))
        group.add(Color(1, 1, 1, 1))
        group.add(
            Rectangle(
                texture=self._legend_texture, pos=(left, middle - height / 2), size=(width, height)
            )
        )
        for texture, x in ((title, left - 10 - title.width), (value, left + width + 8)):
            group.add(
                Rectangle(
                    texture=texture, size=texture.size, pos=(x, round(middle - texture.height / 2))
                )
            )
