from typing import Any

import numpy as np
from kivy.graphics import InstructionGroup

from physics_sim.core import Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import CORNERS, QuadMesh
from physics_sim.rendering.shared.text import TextTextureCache, add_text
from physics_sim.ui.utils import color_to_rgba, format_numbers_in_text

_FIELDS = [
    ("position", 2),
    ("local", 2),  # pixels from the center
    ("ring", 2),  # radius in pixels, number of dashes or 0
    ("tint", 4),
]
_VERTEX_SHADER = """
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
_FRAGMENT_SHADER = """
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


class ForceMarkers:
    """Marks that forces put in the simulation, such as a circle around their center."""

    def __init__(self, layers: Layers, text: TextTextureCache):
        self._rings = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER)
        self._texts = InstructionGroup()
        layers.markers.add(self._rings.instructions)
        layers.markers.add(self._texts)
        self._text = text

    def clear(self) -> None:
        self._rings.clear()
        self._texts.clear()

    def draw(self, viewport: Viewport, markers: list[dict[str, Any]]) -> None:
        """Markers are given as the overlays of ``Force.get_render_data``."""
        circles = [m for m in markers if m.get("kind") in ("circle", "dashed_circle")]
        texts = [m for m in markers if m.get("kind") == "text"]
        radii = self._draw_circles(viewport, circles)

        self._texts.clear()
        for marker in texts:
            # A text belongs to the circle at the same place, so put it beside that
            same_place = [
                radius
                for circle, radius in zip(circles, radii)
                if np.array_equal(circle["position"], marker["position"])
            ]
            texture = self._text.get(
                format_numbers_in_text(str(marker.get("text", ""))),
                float(marker.get("size", 10)) + 3,
                color_to_rgba(marker.get("color", (30, 30, 30))),
                True,
            )
            x, y = viewport.to_screen(np.array(marker["position"], dtype=np.float64))
            add_text(self._texts, texture, x + max(same_place, default=0.0) + 8, y, backing=True)

    def _draw_circles(self, viewport: Viewport, circles: list[dict[str, Any]]) -> np.ndarray:
        """Returns the radii in pixels."""
        if not circles:
            self._rings.clear()
            return np.zeros(0)
        positions = np.array([m["position"] for m in circles], dtype=np.float64)
        radii = np.array([float(m["radius"]) for m in circles])
        radii = np.maximum(radii * viewport.pixels_per_unit_at(positions), 2.0)

        quads = self._rings.new_quads(len(circles))
        quads["local"] = CORNERS * (radii + 4.0)[:, None, None]
        quads["position"] = viewport.to_screen(positions)[:, None] + quads["local"]
        dashes = np.where([m["kind"] == "dashed_circle" for m in circles], 32.0, 0.0)
        quads["ring"] = np.column_stack([radii, dashes])[:, None]
        tints = [color_to_rgba(m.get("color", (80, 80, 80))) for m in circles]
        quads["tint"] = np.array(tints)[:, None]
        self._rings.draw(quads)
        return radii
