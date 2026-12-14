import numpy as np

from physics_sim.core import ForceField, Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import QuadMesh
from physics_sim.rendering.shared.strength_colors import RAMP_GLSL, ramp
from physics_sim.rendering.shared.text import TextTextureCache

from .base import KivyForceRenderer

_FIELDS = [
    ("position", 2),
    ("trail", 4),  # pixels across, half width, strength, opacity
]
_VERTEX_SHADER = """
$HEADER$
attribute vec4 vTrail;
varying vec4 trail;

void main() {
    trail = vTrail;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""
_FRAGMENT_SHADER = """
$HEADER$
varying vec4 trail;
""" + RAMP_GLSL + """
void main() {
    float coverage = clamp(trail.y - abs(trail.x) + 0.5, 0.0, 1.0);
    gl_FragColor = vec4(ramp(0.42 + 0.58 * trail.z), coverage * trail.w);
}
"""

_PARTICLES = {2: 900, 3: 600}
TRAIL_POINTS = 18
TRAIL_INTERVAL = 0.022  # seconds between the points of a trail
MAX_TIME_STEP = 0.05  # so a slow frame doesn't make particles jump


class FlowForces(KivyForceRenderer):
    """Streaks that move along the force, faster where it is stronger."""

    @classmethod
    def get_name(cls) -> str:
        return "flow"

    @classmethod
    def get_legend_colors(cls, strengths: np.ndarray) -> np.ndarray:
        return ramp(0.42 + 0.58 * strengths)

    def __init__(
        self,
        layers: Layers,
        text: TextTextureCache,
        random: np.random.Generator | None = None,
    ):
        super().__init__(layers, text)
        self._mesh = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER)
        layers.field.add(self._mesh.instructions)
        self._random = random or np.random.default_rng()
        self._bounds = np.zeros(0)
        self._trails = np.zeros((0, TRAIL_POINTS, 2))  # newest point first
        self._last_update: float | None = None

    @property
    def particles(self) -> np.ndarray:
        """Where the streaks are now, (n, d)."""
        return self._trails[:, 0]

    def clear_field(self) -> None:
        self._mesh.clear()
        self._last_update = None

    def _restart(self, which: np.ndarray) -> None:
        count = int(which.sum())
        starts = self._random.random((count, len(self._bounds))) * self._bounds
        self._trails[which] = starts[:, None]
        self._directions[which] = 0.0
        self._ages[which] = 0.0
        self._lifetimes[which] = self._random.uniform(1.0, 2.6, count)

    def _reset(self, bounds: np.ndarray) -> None:
        count = _PARTICLES[len(bounds)]
        self._bounds = bounds
        self._trails = np.zeros((count, TRAIL_POINTS, len(bounds)))
        self._directions = np.zeros((count, len(bounds)))
        self._ages = np.zeros(count)
        self._lifetimes = np.zeros(count)
        self._since_trail_point = 0.0
        self._restart(np.ones(count, dtype=bool))
        # Start at different ages so they don't all fade at the same time
        self._ages = self._random.random(count) * self._lifetimes

    def draw_field(self, viewport: Viewport, field: ForceField, time: float) -> None:
        if not np.array_equal(viewport.bounds, self._bounds):
            self._reset(viewport.bounds)
        elapsed = 0.0 if self._last_update is None else time - self._last_update
        self._last_update = time
        strengths = self._move(viewport, field, float(np.clip(elapsed, 0.0, MAX_TIME_STEP)))
        self._draw(viewport, strengths)

    def _move(self, viewport: Viewport, field: ForceField, dt: float) -> np.ndarray:
        outside = ((self.particles < 0.0) | (self.particles > self._bounds)).any(axis=1)
        self._restart(outside | (self._ages > self._lifetimes))

        directions, strengths = field.directions_and_strengths(self.particles)
        # A particle that turns back is stuck at a point that attracts from all sides
        turned_back = np.sum(directions * self._directions, axis=1) < -0.2
        self._ages[turned_back] = self._lifetimes[turned_back] + 1.0
        self._directions = directions

        self._since_trail_point += dt
        if self._since_trail_point >= TRAIL_INTERVAL:
            self._since_trail_point = 0.0
            self._trails[:, 1:] = self._trails[:, :-1].copy()
        speeds = np.where(strengths > 0.0, 45.0 + 190.0 * strengths, 0.0)  # pixels/s
        self._trails[:, 0] += directions * (speeds * dt / viewport.pixels_per_unit)[:, None]
        self._ages += dt
        return strengths

    def _draw(self, viewport: Viewport, strengths: np.ndarray) -> None:
        points = viewport.to_screen(self._trails)
        tangents = np.gradient(points, axis=1)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=2, keepdims=True), 1e-6)
        normals = np.stack([-tangents[..., 1], tangents[..., 0]], axis=-1)

        freshness = 1.0 - np.arange(TRAIL_POINTS) / (TRAIL_POINTS - 1)
        half_widths = 0.35 + freshness
        fade_in = np.clip(self._ages / 0.3, 0.0, 1.0)
        fade_out = np.clip((self._lifetimes - self._ages) / 0.5, 0.0, 1.0)
        visible = np.where(strengths > 0.0, 0.65 + 0.35 * strengths, 0.0)
        opacities = freshness**1.3 * (fade_in * fade_out * visible)[:, None]

        shown = np.flatnonzero(opacities[:, 0] > 0.0)
        quads = np.zeros((len(shown), TRAIL_POINTS - 1, 4), dtype=self._mesh.dtype)
        for corner, (offset, side) in enumerate([(0, -1), (1, -1), (1, 1), (0, 1)]):
            piece = slice(offset, TRAIL_POINTS - 1 + offset)
            across = side * (half_widths[piece] + 1.0)
            quads["position"][:, :, corner] = (
                points[shown, piece] + normals[shown, piece] * across[:, None]
            )
            trail = quads["trail"][:, :, corner]
            trail[..., 0] = across
            trail[..., 1] = half_widths[piece]
            trail[..., 2] = strengths[shown, None]
            trail[..., 3] = opacities[shown, piece]
        self._mesh.draw(quads.reshape(-1, 4))
