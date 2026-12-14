"""Force field as arrows: longer and darker means stronger."""

import numpy as np
from kivy.graphics import InstructionGroup

from ._force_field import ForceField, lattice
from ._quad_mesh import CORNERS, QuadMesh
from ._strength_colors import RAMP_GLSL, ramp

_FIELDS = [
    ("position", 2),
    ("local", 2),  # pixels along and across the arrow
    ("arrow", 4),  # length, strength, opacity, width
]
_VERTEX_SHADER = """
$HEADER$
attribute vec2 vLocal;
attribute vec4 vArrow;
varying vec2 local;
varying vec4 arrow;

void main() {
    local = vLocal;
    arrow = vArrow;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""
_FRAGMENT_SHADER = """
$HEADER$
varying vec2 local;
varying vec4 arrow;
""" + RAMP_GLSL + """
const vec3 INK = vec3(0.13, 0.20, 0.32);

// Coverage of an arrow with a tapered shaft, made thicker by ``grow`` pixels
float coverage(float grow) {
    float head_length = min(arrow.w * 4.6, arrow.x * 0.55);
    float shaft_length = arrow.x - head_length;
    float taper = clamp(local.x / max(shaft_length, 1.0), 0.0, 1.0);
    float shaft = min(
        min(local.x, shaft_length + 1.0 - local.x),
        arrow.w * mix(0.30, 0.62, taper) - abs(local.y)
    );
    float head = 0.92 * min(
        (arrow.x - local.x) * 0.46 - abs(local.y), local.x - shaft_length
    );
    return clamp(max(shaft, head) + grow + 0.5, 0.0, 1.0);
}

void main() {
    vec3 color = arrow.y < 0.0 ? INK : ramp(0.18 + 0.82 * arrow.y);
    // A white edge keeps arrows readable over the grid and over colors
    float inner = coverage(0.0);
    float edge = coverage(1.6);
    gl_FragColor = vec4(mix(vec3(1.0), color, inner), max(inner, edge * 0.75) * arrow.z);
}
"""
_PADDING = 3.0  # pixels around an arrow for its smooth white edge


class ArrowMesh:
    def __init__(self):
        self._mesh = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER)
        self.instructions = self._mesh.instructions

    def clear(self) -> None:
        self._mesh.clear()

    def draw(
        self,
        start: np.ndarray,
        end: np.ndarray,
        strengths: np.ndarray,
        opacities: np.ndarray,
        widths: np.ndarray,
    ) -> None:
        """Arrows between screen points. A negative strength draws plain dark ones."""
        along = end - start
        lengths = np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-6)
        along /= lengths[:, None]
        across = np.column_stack([-along[:, 1], along[:, 0]])
        half_heights = 1.1 * widths + _PADDING + 1.6

        quads = self._mesh.new_quads(len(start))
        local_x = np.where(CORNERS[:, 0] < 0, -_PADDING, lengths[:, None] + _PADDING)
        local_y = CORNERS[:, 1] * half_heights[:, None]
        quads["position"] = (
            start[:, None] + along[:, None] * local_x[..., None] + across[:, None] * local_y[..., None]
        )
        quads["local"] = np.stack([local_x, local_y], axis=-1)
        quads["arrow"] = np.column_stack([lengths, strengths, opacities, widths])[:, None]
        self._mesh.draw(quads)


def place_arrows(
    renderer,
    points: np.ndarray,
    directions: np.ndarray,
    lengths: np.ndarray,
    width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Screen start and end, opacity and width of arrows centered on ``points``.

    Arrows in 3D are sorted back to front, and farther ones are fainter and thinner.
    The last result is the order they were put in.
    """
    half = directions * lengths[:, None] / 2.0
    if renderer.dimensions == 2:
        start, end = renderer.to_screen(points - half), renderer.to_screen(points + half)
        ones = np.ones(len(points))
        return start, end, ones, width * ones, np.arange(len(points))
    depths = renderer.project_points_3d(points)[:, 2]
    nearness = 1.0 - (depths - depths.min()) / max(np.ptp(depths), 1e-6)
    order = np.argsort(-depths, kind="stable")
    start, end = renderer.to_screen(points - half), renderer.to_screen(points + half)
    opacities, widths = 0.5 + 0.5 * nearness, width * (0.7 + 0.5 * nearness)
    return start[order], end[order], opacities[order], widths[order], order


class ArrowsView:
    _SPACING_2D = 62.0  # pixels
    _SPACING_3D = 100.0

    def __init__(self):
        self.below_grid = InstructionGroup()
        self._mesh = ArrowMesh()
        self.above_grid = self._mesh.instructions

    @staticmethod
    def legend_colors(strengths: np.ndarray) -> np.ndarray:
        return ramp(0.18 + 0.82 * strengths)

    def clear(self) -> None:
        self._mesh.clear()

    def glass_over(self, points: np.ndarray) -> None:
        return None

    def update(self, renderer, field: ForceField, now: float) -> None:
        pixels = self._SPACING_2D if renderer.dimensions == 2 else self._SPACING_3D
        spacing = pixels / renderer.pixels_per_unit
        points = lattice(renderer.sim_bounds, spacing)
        directions, strengths = field.directions_and_strengths(points)
        shown = strengths > 0.0
        if not shown.any():
            self.clear()
            return
        points, directions, strengths = points[shown], directions[shown], strengths[shown]
        lengths = (0.30 + 0.70 * strengths) * 0.8 * spacing
        start, end, opacities, widths, order = place_arrows(
            renderer, points, directions, lengths, width=2.7
        )
        self._mesh.draw(start, end, strengths[order], opacities, widths)
