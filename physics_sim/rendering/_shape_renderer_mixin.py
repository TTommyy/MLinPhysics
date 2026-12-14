import math

import numpy as np
from kivy.graphics import Color, Ellipse, InstructionGroup, Line, Rectangle

from physics_sim.ui.utils import color_to_rgba

from ._shape_slots_3d import BoxSlot, SphereSlot

OUTLINE_COLOR = (0.0, 0.0, 0.0, 1.0)
SELECTION_COLOR = (1.0, 0.85, 0.0, 1.0)

# Box faces: (corner indices, outward normal, shade factor)
_BOX_FACES = (
    ((4, 5, 6, 7), (0.0, 0.0, 1.0), 1.12),  # +Z top
    ((0, 3, 2, 1), (0.0, 0.0, -1.0), 0.65),  # -Z bottom
    ((1, 2, 6, 5), (1.0, 0.0, 0.0), 0.95),  # +X right
    ((0, 4, 7, 3), (-1.0, 0.0, 0.0), 0.78),  # -X left
    ((2, 3, 7, 6), (0.0, 1.0, 0.0), 0.86),  # +Y back
    ((0, 1, 5, 4), (0.0, -1.0, 0.0), 0.92),  # -Y front
)

RING_SEGMENTS = 18
_RING_ANGLES = np.linspace(0.0, 2.0 * math.pi, RING_SEGMENTS + 1)
# Points around a unit circle in the ball's own XY plane, shape (points, 3)
_RING_POINTS = np.column_stack(
    [np.cos(_RING_ANGLES), np.sin(_RING_ANGLES), np.zeros_like(_RING_ANGLES)]
)


def _position_3d(position) -> tuple[float, float, float]:
    return (position[0], position[1], position[2] if len(position) >= 3 else 0.0)


def _rotation_vector(orientation) -> tuple[float, float, float]:
    if isinstance(orientation, (list, tuple, np.ndarray)) and len(orientation) == 3:
        return tuple(orientation)
    return (0.0, 0.0, float(orientation))


def _ring_offsets(radii: np.ndarray, rot_vecs: np.ndarray) -> np.ndarray:
    """Ring points relative to each ball's center, shape (balls, points, 3).

    Rotates every ring by its ball's rotation vector using Rodrigues' formula.
    """
    angles = np.linalg.norm(rot_vecs, axis=1)
    # Dividing by 1 for a zero rotation leaves a zero axis, so the ring stays put.
    axes = (rot_vecs / np.where(angles > 0.0, angles, 1.0)[:, None])[:, None, :]
    cos_a = np.cos(angles)[:, None, None]
    sin_a = np.sin(angles)[:, None, None]
    along_axis = np.sum(axes * _RING_POINTS, axis=2, keepdims=True)
    rotated = (
        _RING_POINTS * cos_a
        + np.cross(axes, _RING_POINTS) * sin_a
        + axes * along_axis * (1.0 - cos_a)
    )
    return radii[:, None, None] * rotated


class ShapeRendererMixin:
    """Mixin for rendering 2D (circle, rectangle) and 3D (sphere, box) entities."""

    entities_group: InstructionGroup

    def _init_shape_renderer(self) -> None:
        self._shadows_3d = InstructionGroup()
        self._bodies_3d = InstructionGroup()
        self._reset_entity_pools()
        self.selected_entity_ids: set[str] = set()

    def _reset_entity_pools(self) -> None:
        """Remove all entity shapes, 2D and 3D."""
        self.entities_group.clear()
        self._entity_pool: list[dict] = []
        self._entity_pool_kinds: list[str] = []
        self._shadows_3d.clear()
        self._bodies_3d.clear()
        self._showing_3d = False
        self._slots_3d: list[SphereSlot | BoxSlot] = []
        self._slot_types_3d: list[type] = []

    @staticmethod
    def _shape_kind(render_data: dict) -> str | None:
        render_type = render_data.get("render_type", render_data.get("type"))
        if render_type in ("circle", "circle_static"):
            return "circle"
        if render_type == "rectangle":
            return "rectangle"
        if render_type in ("sphere", "sphere_static"):
            return "sphere"
        if render_type == "box":
            return "box"
        return None

    def _rebuild_entity_pool(self, kinds: list[str]) -> None:
        self._reset_entity_pools()
        for kind in kinds:
            fill_color = Color(0.5, 0.5, 0.5, 1)
            outline_color = Color(*OUTLINE_COLOR)
            if kind == "circle":
                shape = Ellipse(pos=(0, 0), size=(0, 0))
                outline = Line(circle=(0, 0, 1), width=1.0)
                spoke = Line(points=[], width=1.2)
                for instr in (fill_color, shape, outline_color, outline, spoke):
                    self.entities_group.add(instr)
                self._entity_pool.append({
                    "kind": kind,
                    "fill_color": fill_color,
                    "shape": shape,
                    "outline_color": outline_color,
                    "outline": outline,
                    "spoke": spoke,
                })
            else:
                shape = Rectangle(pos=(0, 0), size=(0, 0))
                outline = Line(rectangle=(0, 0, 0, 0), width=1.0)
                for instr in (fill_color, shape, outline_color, outline):
                    self.entities_group.add(instr)
                self._entity_pool.append({
                    "kind": kind,
                    "fill_color": fill_color,
                    "shape": shape,
                    "outline_color": outline_color,
                    "outline": outline,
                })
        self._entity_pool_kinds = list(kinds)

    def render_entities(self, render_data: list[dict]) -> None:
        """Render entities from engine render-data dicts (supports 2D and 3D)."""
        items = [(d, self._shape_kind(d)) for d in render_data]
        items = [(d, k) for d, k in items if k is not None]

        has_3d = getattr(self, "dimensions", 2) == 3 or any(
            k in ("sphere", "box") for _, k in items
        )
        if has_3d:
            self._render_entities_3d(items)
            return

        kinds = [k for _, k in items]
        if self._showing_3d or kinds != self._entity_pool_kinds:
            self._rebuild_entity_pool(kinds)
        for slot, (data, _) in zip(self._entity_pool, items):
            self._update_entity_slot_2d(slot, data)

    def _render_entity(self, render_data: dict) -> None:
        """Render a single entity (convenience wrapper)."""
        self.render_entities([render_data])

    def _update_entity_slot_2d(self, slot: dict, data: dict) -> None:
        pos = data["position"]
        pos_x, pos_y = pos[0], pos[1]
        sx = self.physics_to_screen_x(float(pos_x))
        sy = self.physics_to_screen_y(float(pos_y))
        selected = data.get("id") in self.selected_entity_ids
        slot["fill_color"].rgba = color_to_rgba(data.get("color"))
        slot["outline_color"].rgba = SELECTION_COLOR if selected else OUTLINE_COLOR
        render_type = data.get("render_type")
        if slot["kind"] == "circle":
            r = max(0.5, float(data["radius"]) * self.scale)
            slot["shape"].pos = (sx - r, sy - r)
            slot["shape"].size = (2 * r, 2 * r)
            width = 1.5 if render_type == "circle" else 2.0
            slot["outline"].width = 3.0 if selected else width
            slot["outline"].circle = (sx, sy, r)
            if data.get("enable_rotation"):
                theta = float(data.get("orientation", 0.0))
                slot["spoke"].points = [
                    sx,
                    sy,
                    sx + r * math.cos(theta),
                    sy + r * math.sin(theta),
                ]
            else:
                slot["spoke"].points = []
        else:
            w = max(1.0, float(data["width"]) * self.scale)
            h = max(1.0, float(data["height"]) * self.scale)
            slot["shape"].pos = (sx - w / 2, sy - h / 2)
            slot["shape"].size = (w, h)
            slot["outline"].width = 3.0 if selected else 1.5
            slot["outline"].rectangle = (sx - w / 2, sy - h / 2, w, h)

    # ------------------------------------------------------------------ 3D rendering
    def _render_entities_3d(self, items: list[tuple[dict, str]]) -> None:
        if not self._showing_3d:
            self._reset_entity_pools()
            # All shadows are drawn first so they always lie on the z=0 floor
            self.entities_group.add(self._shadows_3d)
            self.entities_group.add(self._bodies_3d)
            self._showing_3d = True
        if not items:
            self._arrange_slots_3d([])
            return

        centers = np.array([_position_3d(data["position"]) for data, _ in items])
        projected = self.project_points_3d(centers)
        # Sort back-to-front by camera depth (largest drawn first)
        order = np.argsort(-projected[:, 2], kind="stable")
        centers = centers[order]
        items = [items[i] for i in order.tolist()]
        floor_points = centers * (1.0, 1.0, 0.0)

        self._arrange_slots_3d([BoxSlot if k == "box" else SphereSlot for _, k in items])
        rings = self._orientation_rings(items, centers)
        for i, (slot, (data, kind), center, on_screen, on_floor) in enumerate(
            zip(
                self._slots_3d,
                items,
                centers.tolist(),
                projected[order].tolist(),
                self.project_points_3d(floor_points).tolist(),
            )
        ):
            selected = data.get("id") in self.selected_entity_ids
            if kind == "box":
                self._update_box_3d(slot, center, data, selected)
                continue
            x, y, _, _ = on_screen
            radius = float(data["radius"])
            if kind == "sphere" and center[2] > radius * 0.2:
                floor_x, floor_y, _, floor_fp = on_floor
                shadow_r = max(1.0, radius * self._scale_3d * floor_fp * 0.85)
                slot.show_shadow(floor_x, floor_y, shadow_r, x, y)
            else:
                slot.hide_shadow()
            self._update_sphere_3d(slot, on_screen, data, selected, rings.get(i))

    def _arrange_slots_3d(self, slot_types: list[type]) -> None:
        """Make ``_slots_3d`` hold one slot of each given type, in drawing order."""
        if slot_types == self._slot_types_3d:
            return
        spare: dict[type, list] = {SphereSlot: [], BoxSlot: []}
        for slot in reversed(self._slots_3d):
            spare[type(slot)].append(slot)
        self._slots_3d = [
            spare[slot_type].pop() if spare[slot_type] else slot_type()
            for slot_type in slot_types
        ]
        self._slot_types_3d = slot_types

        self._shadows_3d.clear()
        self._bodies_3d.clear()
        for slot in self._slots_3d:
            self._bodies_3d.add(slot.group)
            if isinstance(slot, SphereSlot):
                self._shadows_3d.add(slot.shadow_group)

    def _orientation_rings(
        self, items: list[tuple[dict, str]], centers: np.ndarray
    ) -> dict[int, list[float]]:
        """Screen points of each rotating ball's ring, by index in ``items``."""
        rotating = [
            i
            for i, (data, kind) in enumerate(items)
            if kind != "box" and data.get("enable_rotation")
        ]
        if not rotating:
            return {}
        balls = [items[i][0] for i in rotating]
        radii = np.array([float(ball["radius"]) for ball in balls])
        rot_vecs = np.array(
            [_rotation_vector(ball.get("orientation", 0.0)) for ball in balls],
            dtype=np.float64,
        )
        points = centers[rotating][:, None, :] + _ring_offsets(radii, rot_vecs)
        screen = self.project_points_3d(points)[..., :2]
        return dict(zip(rotating, screen.reshape(len(rotating), -1).tolist()))

    def _update_sphere_3d(
        self,
        slot: SphereSlot,
        on_screen: list[float],
        data: dict,
        selected: bool,
        ring_points: list[float] | None,
    ) -> None:
        x, y, _, fp = on_screen
        is_static = data.get("render_type") in ("sphere_static", "circle_static")
        slot.update(
            x,
            y,
            max(1.5, float(data["radius"]) * self._scale_3d * fp),
            color_to_rgba(data.get("color")),
            ring_points,
            SELECTION_COLOR if selected else OUTLINE_COLOR,
            3.0 if selected else (2.0 if is_static else 1.4),
        )

    def _update_box_3d(
        self, slot: BoxSlot, center: list[float], data: dict, selected: bool
    ) -> None:
        px, py, pz = center
        hw = 0.5 * float(data["width"])
        hh = 0.5 * float(data["height"])
        hd = 0.5 * float(data.get("depth", data["height"]))
        verts = [
            (px - hw, py - hh, pz - hd),
            (px + hw, py - hh, pz - hd),
            (px + hw, py + hh, pz - hd),
            (px - hw, py + hh, pz - hd),
            (px - hw, py - hh, pz + hd),
            (px + hw, py - hh, pz + hd),
            (px + hw, py + hh, pz + hd),
            (px - hw, py + hh, pz + hd),
        ]
        corners = [self.project_3d(*vert)[:2] for vert in verts]

        r, g, b, a = color_to_rgba(data.get("color"))
        cam_x, cam_y, cam_z = self._cam_dir
        faces = [
            ((min(1.0, r * shade), min(1.0, g * shade), min(1.0, b * shade), a), face)
            for face, (nx, ny, nz), shade in _BOX_FACES
            if nx * cam_x + ny * cam_y + nz * cam_z > 0.0
        ]
        slot.update(
            corners,
            faces,
            SELECTION_COLOR if selected else OUTLINE_COLOR,
            2.8 if selected else 1.3,
        )
