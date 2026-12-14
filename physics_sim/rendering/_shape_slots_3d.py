"""Reusable sets of Kivy instructions, each drawing one 3D sphere or box.

Creating Kivy instructions is slow, so a slot is created once and then updated to
show whichever entity needs it. Parts an entity doesn't need are given empty
geometry, which draws nothing.
"""

from kivy.graphics import Color, Ellipse, InstructionGroup, Line, Triangle

RGBA = tuple[float, float, float, float]

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)  # fmt: skip
# The camera sees at most one face of each opposite pair
MAX_VISIBLE_FACES = 3
_NO_TRIANGLE = (0.0,) * 6


def _group(*instructions) -> InstructionGroup:
    group = InstructionGroup()
    for instruction in instructions:
        group.add(instruction)
    return group


class SphereSlot:
    def __init__(self):
        self._shadow = Ellipse(pos=(0, 0), size=(0, 0))
        self._shadow_stem = Line(points=[], width=1.0)
        self.shadow_group = _group(
            Color(0.15, 0.16, 0.20, 0.18),
            self._shadow,
            Color(0.35, 0.37, 0.42, 0.28),
            self._shadow_stem,
        )
        self._has_shadow = False

        self._fill_color = Color()
        self._disc = Ellipse(pos=(0, 0), size=(0, 0))
        self._highlight_color = Color()
        self._highlight = Ellipse(pos=(0, 0), size=(0, 0))
        self._ring = Line(points=[], width=1.1)
        self._outline_color = Color()
        self._outline = Line(circle=(0, 0, 1), width=1.4)
        self.group = _group(
            self._fill_color,
            self._disc,
            self._highlight_color,
            self._highlight,
            Color(0.1, 0.1, 0.1, 0.65),
            self._ring,
            self._outline_color,
            self._outline,
        )
        self._has_ring = False
        self._rgba: RGBA | None = None

    def show_shadow(self, x: float, y: float, r: float, ball_x: float, ball_y: float):
        self._shadow.pos = (x - r, y - r * 0.55)
        self._shadow.size = (2 * r, 1.1 * r)
        self._shadow_stem.points = [x, y, ball_x, ball_y]
        self._has_shadow = True

    def hide_shadow(self):
        if self._has_shadow:
            self._shadow.size = (0, 0)
            self._shadow_stem.points = []
            self._has_shadow = False

    def update(
        self,
        x: float,
        y: float,
        r: float,
        rgba: RGBA,
        ring_points: list[float] | None,
        outline_rgba: RGBA,
        outline_width: float,
    ):
        if rgba != self._rgba:
            self._rgba = rgba
            self._fill_color.rgba = rgba
            # Specular highlight for 3D depth cue
            self._highlight_color.rgba = (
                min(1.0, rgba[0] * 0.45 + 0.55),
                min(1.0, rgba[1] * 0.45 + 0.55),
                min(1.0, rgba[2] * 0.45 + 0.55),
                0.55,
            )
        self._disc.pos = (x - r, y - r)
        self._disc.size = (2 * r, 2 * r)
        highlight_r = r * 0.36
        self._highlight.pos = (
            x - r * 0.45 - highlight_r * 0.5,
            y + r * 0.25 - highlight_r * 0.5,
        )
        self._highlight.size = (highlight_r * 1.4, highlight_r * 1.1)

        # Orientation meridian ring when rotation is enabled
        if ring_points is not None:
            self._ring.points = ring_points
            self._has_ring = True
        elif self._has_ring:
            self._ring.points = []
            self._has_ring = False

        self._outline_color.rgba = outline_rgba
        self._outline.width = outline_width
        self._outline.circle = (x, y, r)


class BoxSlot:
    def __init__(self):
        self._faces = [
            (Color(), Triangle(points=_NO_TRIANGLE), Triangle(points=_NO_TRIANGLE))
            for _ in range(MAX_VISIBLE_FACES)
        ]
        self._edge_color = Color()
        self._edges = [Line(points=[], width=1.3) for _ in BOX_EDGES]
        self.group = _group(
            *(part for face in self._faces for part in face),
            self._edge_color,
            *self._edges,
        )
        self._shown: tuple | None = None

    def update(
        self,
        corners: list[tuple[float, float]],
        faces: list[tuple[RGBA, tuple[int, int, int, int]]],
        edge_rgba: RGBA,
        edge_width: float,
    ):
        """Show a box given its 8 screen corners and the faces the camera can see."""
        # Boxes are static, so usually nothing has changed since the last frame
        shown = (corners, faces, edge_rgba, edge_width)
        if shown == self._shown:
            return
        self._shown = shown

        for i, (color, first, second) in enumerate(self._faces):
            if i < len(faces):
                color.rgba, (a, b, c, d) = faces[i]
                first.points = (*corners[a], *corners[b], *corners[c])
                second.points = (*corners[a], *corners[c], *corners[d])
            else:
                first.points = second.points = _NO_TRIANGLE
        self._edge_color.rgba = edge_rgba
        for line, (a, b) in zip(self._edges, BOX_EDGES):
            line.width = edge_width
            line.points = (*corners[a], *corners[b])
