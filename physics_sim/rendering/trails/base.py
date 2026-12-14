"""Trails as many short pieces that stay on the graphics card."""

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from kivy.graphics import InstructionGroup
from kivy.metrics import dp

from physics_sim.core import ShownTrails, TrailBlock, TrailRenderer, Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import CORNERS, MAX_QUADS_PER_MESH, QuadMesh
from physics_sim.trail_settings import TrailSettings
from physics_sim.ui.utils import color_to_rgba

_LINE_WIDTH = 1.5  # dp
_DOT_RADIUS = 1.6  # dp
_MAX_LUMINANCE = 0.6  # lighter colors are hard to see on the white background

_FIELDS = [
    ("start", 3),  # in the simulation, with z = 0 in 2D
    ("end", 3),
    ("corner", 2),
    ("step", 1),  # of the start, counted from the mesh's origin
    ("color", 3),
]
_VERTEX_SHADER = """
$HEADER$
attribute vec3 vStart;
attribute vec3 vEnd;
attribute vec2 vCorner;
attribute float vStep;
attribute vec3 vColor;
varying vec2 place;  // pixels along and across the piece, from its start
varying float piece_length;
varying vec4 tint;
// Rows of Viewport.screen_matrix
uniform vec4 matrix_x;
uniform vec4 matrix_y;
uniform vec4 matrix_z;
uniform vec4 matrix_w;
uniform float shown_step;
uniform float oldest_step;
uniform float half_width;
uniform float dot_steps;
uniform float fade_steps;

@PIECE_OPACITY@

vec2 to_screen(vec3 point) {
    vec4 p = vec4(point, 1.0);
    vec4 screen = vec4(dot(matrix_x, p), dot(matrix_y, p), dot(matrix_z, p), dot(matrix_w, p));
    return screen.xy / screen.w;
}

void main() {
    float age = shown_step - vStep;
    float visible = age > 0.0 && vStep >= oldest_step ? piece_opacity(vStep, age) : 0.0;
    if (visible <= 0.0) {
        place = vec2(0.0);
        piece_length = 0.0;
        tint = vec4(0.0);
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // all corners at one point off screen
        return;
    }
    vec2 start = to_screen(vStart);
    vec2 end = DRAWS_DOTS ? start : to_screen(mix(vStart, vEnd, min(age, 1.0)));
    piece_length = distance(start, end);
    vec2 along = piece_length > 1e-4 ? (end - start) / piece_length : vec2(1.0, 0.0);
    vec2 across = vec2(-along.y, along.x);
    float reach = half_width + 0.5;
    // Round ends overlap, which would show as beads on a see-through trail
    float past_end = visible < 1.0 ? 0.0 : reach;
    place.x = vCorner.x < 0.0 ? -past_end : piece_length + past_end;
    place.y = vCorner.y * reach;
    tint = vec4(vColor, visible);
    gl_Position = projection_mat * modelview_mat
        * vec4(start + place.x * along + place.y * across, 0.0, 1.0);
}
"""
_FRAGMENT_SHADER = """
$HEADER$
varying vec2 place;
varying float piece_length;
varying vec4 tint;
uniform float half_width;

void main() {
    float past_end = place.x - clamp(place.x, 0.0, piece_length);
    float coverage = clamp(half_width + 0.5 - length(vec2(past_end, place.y)), 0.0, 1.0);
    gl_FragColor = vec4(tint.rgb, tint.a * coverage);
}
"""


def _trail_color(color) -> np.ndarray:
    rgb = np.array(color_to_rgba(color)[:3])
    luminance = float(rgb @ (0.299, 0.587, 0.114))
    return rgb * min(1.0, _MAX_LUMINANCE / max(luminance, 1e-9))


@dataclass
class _Pieces:
    """Parts of trails, oldest first."""

    starts: np.ndarray  # (n, dimensions)
    ends: np.ndarray
    steps: np.ndarray  # (n,) int64, of the starts
    colors: np.ndarray  # (n, 3)

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, part: slice) -> "_Pieces":
        return _Pieces(self.starts[part], self.ends[part], self.steps[part], self.colors[part])


class _PieceMesh:
    """Up to ``capacity`` pieces.

    Steps are counted from ``origin``, because 32-bit floats can't tell large ones apart.
    """

    def __init__(self, mesh: QuadMesh, capacity: int):
        self.mesh = mesh
        self.origin = 0
        self.count = 0
        # A mesh reads its quads when it is drawn, so each one needs its own
        self._quads = mesh.new_quads(capacity)
        self._quads["corner"] = CORNERS

    def restart(self, origin: int) -> None:
        self.origin = origin
        self.count = 0

    @property
    def room(self) -> int:
        return len(self._quads) - self.count

    def add(self, pieces: _Pieces) -> None:
        quads = self._quads[self.count : self.count + len(pieces)]
        dimensions = pieces.starts.shape[1]
        quads["start"][..., :dimensions] = pieces.starts[:, None]
        quads["end"][..., :dimensions] = pieces.ends[:, None]
        quads["step"] = (pieces.steps - self.origin)[:, None, None]
        quads["color"] = pieces.colors[:, None]
        self.count += len(pieces)

    def send(self) -> None:
        self.mesh.draw(self._quads[: self.count])


class ShaderTrails(TrailRenderer):
    """Pieces between two steps of a ball, which the shader places on screen.

    The pieces are in one mesh after another. Only the newest one is still filled, so a
    frame sends little, and moving the camera sends nothing. Each style is a subclass that
    says how visible a piece is.
    """

    @classmethod
    @abstractmethod
    def get_style_shader(cls) -> str:
        """GLSL that defines ``float piece_opacity(float step, float age)``, both in steps.

        ``step`` is counted from a multiple of ``dot_steps``. It can use ``dot_steps`` and
        ``fade_steps``. Pieces with opacity 0 aren't drawn.
        """

    @classmethod
    def draws_dots(cls) -> bool:
        """Whether a piece is a dot at its start instead of a line."""
        return False

    def __init__(self, layers: Layers, settings: TrailSettings):
        self._settings = settings
        self._capacity = max(1, min(MAX_QUADS_PER_MESH, settings.max_pieces // 4))
        self._vertex_shader = _VERTEX_SHADER.replace(
            "@PIECE_OPACITY@", self.get_style_shader()
        ).replace("DRAWS_DOTS", "true" if self.draws_dots() else "false")
        self._half_width = dp(_DOT_RADIUS) if self.draws_dots() else dp(_LINE_WIDTH) / 2
        self._instructions = InstructionGroup()
        layers.trails.add(self._instructions)
        self._meshes: list[_PieceMesh] = []  # oldest first
        self._spare: list[_PieceMesh] = []  # dropped ones, to be used again
        self._shown: tuple | None = None  # what the meshes were made from
        self._colors: dict[str, np.ndarray] = {}
        self._last_key = -1  # of the newest block that was sent
        self._last_rows = 0  # how many of its rows were sent
        self.pieces_sent = 0  # how many were given to the graphics card so far

    def clear(self) -> None:
        self._shown = None
        self._drop_meshes(len(self._meshes))
        self._free_spare_meshes(keep=0)

    def render(self, viewport: Viewport, trails: ShownTrails) -> None:
        history = trails.history
        # Colors may be lists, which can change in place
        colors = {i: c if c is None else tuple(c) for i, c in trails.colors.items()}
        shown = (history, history.revision, colors)
        if shown != self._shown:
            self._drop_meshes(len(self._meshes))
            self._shown = shown
            self._colors = {i: _trail_color(color) for i, color in colors.items()}
            self._last_key, self._last_rows = -1, 0
        blocks = history.blocks()
        if blocks:
            self._send(self._new_pieces(blocks))
            self._free_spare_meshes(keep=1)
            self._last_key, self._last_rows = blocks[-1].key, len(blocks[-1].positions)
        self._set_uniforms(viewport, trails, blocks)

    # ------------------------------------------------------------------ pieces
    def _new_pieces(self, blocks: list[TrailBlock]) -> list[_Pieces]:
        """What wasn't sent yet, at most as much as can be shown."""
        found = []
        missing = self._settings.max_pieces
        for block in reversed(blocks):
            if block.key < self._last_key or missing <= 0:
                break
            first_row = self._last_rows - 1 if block.key == self._last_key else 0
            pieces = self._block_pieces(block, first_row, missing)
            found.append(pieces)
            missing -= len(pieces)
        return found[::-1]

    def _block_pieces(self, block: TrailBlock, first_row: int, limit: int) -> _Pieces:
        """The newest pieces of the shown balls from this row on."""
        columns = [i for i, ball_id in enumerate(block.ids) if ball_id in self._colors]
        rows = len(block.positions)
        if columns:
            first_row = max(first_row, rows - 1 - -(-limit // len(columns)))
        positions = block.positions[first_row:, columns]
        colors = np.array([self._colors[block.ids[i]] for i in columns], dtype=np.float32)
        steps = block.first_step + np.arange(first_row, rows - 1)
        dimensions = positions.shape[2]
        pieces = _Pieces(
            positions[:-1].reshape(-1, dimensions),
            positions[1:].reshape(-1, dimensions),
            np.repeat(steps, len(columns)),
            np.tile(colors.reshape(-1, 3), (len(steps), 1)),
        )
        return pieces[max(0, len(pieces) - limit) :]

    def _send(self, parts: list[_Pieces]) -> None:
        self._make_room(sum(len(pieces) for pieces in parts))
        changed: list[_PieceMesh] = []
        for pieces in parts:
            while len(pieces):
                if not self._meshes or not self._meshes[-1].room:
                    self._add_mesh(int(pieces.steps[0]))
                mesh = self._meshes[-1]
                if not changed or changed[-1] is not mesh:
                    changed.append(mesh)
                fitting = mesh.room
                mesh.add(pieces[:fitting])
                pieces = pieces[fitting:]
        for mesh in changed:
            mesh.send()
            self.pieces_sent += mesh.count

    def _make_room(self, count: int) -> None:
        kept = np.cumsum([mesh.count for mesh in self._meshes[::-1]])
        fitting = int((kept + count <= self._settings.max_pieces).sum())
        self._drop_meshes(len(self._meshes) - fitting)

    def _drop_meshes(self, count: int) -> None:
        """Remove the oldest ones."""
        for mesh in self._meshes[:count]:
            self._instructions.remove(mesh.mesh.instructions)
            self._spare.append(mesh)
        del self._meshes[:count]

    def _free_spare_meshes(self, keep: int) -> None:
        while len(self._spare) > keep:
            # Frees megabytes now, and not when Python next looks for cycles
            self._spare.pop().mesh.clear()

    def _add_mesh(self, first_step: int) -> None:
        if self._spare:
            piece_mesh = self._spare.pop()
        else:
            mesh = QuadMesh(_FIELDS, self._vertex_shader, _FRAGMENT_SHADER)
            mesh.set_uniforms(half_width=self._half_width, dot_steps=self._settings.dot_steps)
            piece_mesh = _PieceMesh(mesh, self._capacity)
        piece_mesh.restart(first_step - first_step % self._settings.dot_steps)
        self._instructions.add(piece_mesh.mesh.instructions)
        self._meshes.append(piece_mesh)

    # ------------------------------------------------------------------ what is visible
    def _set_uniforms(
        self, viewport: Viewport, trails: ShownTrails, blocks: list[TrailBlock]
    ) -> None:
        """Place the pieces, and hide those that aren't shown yet or were dropped."""
        rows = dict(zip(("matrix_x", "matrix_y", "matrix_z", "matrix_w"), viewport.screen_matrix()))
        oldest = min((block.first_step for block in blocks), default=trails.step)
        fade_steps = self._settings.fade_seconds / trails.timestep
        for piece_mesh in self._meshes:
            piece_mesh.mesh.set_uniforms(
                shown_step=trails.step - piece_mesh.origin,
                oldest_step=oldest - piece_mesh.origin,
                fade_steps=fade_steps,
                **rows,
            )
