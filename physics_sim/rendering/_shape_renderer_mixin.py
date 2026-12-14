import math

import numpy as np
from kivy.graphics import Color, Ellipse, InstructionGroup, Line, Rectangle, Triangle

from physics_sim.ui.utils import color_to_rgba

OUTLINE_COLOR = (0.0, 0.0, 0.0, 1.0)
SELECTION_COLOR = (1.0, 0.85, 0.0, 1.0)


RING_SEGMENTS = 18
_RING_ANGLES = np.linspace(0.0, 2.0 * math.pi, RING_SEGMENTS + 1)
# Points around a unit circle in the ball's own XY plane, shape (points, 3)
_RING_POINTS = np.column_stack(
    [np.cos(_RING_ANGLES), np.sin(_RING_ANGLES), np.zeros_like(_RING_ANGLES)]
)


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
        self._entity_pool: list[dict] = []
        self._entity_pool_kinds: list[str] = []
        self.selected_entity_ids: set[str] = set()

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
        self.entities_group.clear()
        self._entity_pool = []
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
        if kinds != self._entity_pool_kinds:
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
        self._entity_pool = []
        self._entity_pool_kinds = []
        group = self.entities_group
        group.clear()
        if not items:
            return

        # Sort back-to-front by camera depth (largest z_cam drawn first)
        depth_tagged = []
        for data, kind in items:
            pos = data["position"]
            px = float(pos[0])
            py = float(pos[1])
            pz = float(pos[2]) if len(pos) >= 3 else 0.0
            sx, sy, z_cam, fp = self.project_3d(px, py, pz)
            depth_tagged.append((z_cam, sx, sy, fp, px, py, pz, data, kind))

        depth_tagged.sort(key=lambda entry: entry[0], reverse=True)

        # Draw ground shadows first so they always lie on the z=0 floor
        for _, sx, sy, _, px, py, pz, data, kind in depth_tagged:
            if kind == "sphere":
                r_phys = float(data["radius"])
                if pz > r_phys * 0.2:
                    sh_x, sh_y, _, sh_fp = self.project_3d(px, py, 0.0)
                    sh_r = max(1.0, r_phys * self._scale_3d * sh_fp * 0.85)
                    group.add(Color(0.15, 0.16, 0.20, 0.18))
                    group.add(
                        Ellipse(
                            pos=(sh_x - sh_r, sh_y - sh_r * 0.55),
                            size=(2 * sh_r, 1.1 * sh_r),
                        )
                    )
                    group.add(Color(0.35, 0.37, 0.42, 0.28))
                    group.add(Line(points=[sh_x, sh_y, sx, sy], width=1.0))

        rings = self._orientation_rings(depth_tagged)

        # Draw 3D bodies back-to-front
        for i, (_, sx, sy, fp, px, py, pz, data, kind) in enumerate(depth_tagged):
            selected = data.get("id") in self.selected_entity_ids
            if kind in ("sphere", "circle"):
                self._draw_sphere_3d(group, sx, sy, fp, data, selected, rings.get(i))
            else:
                self._draw_box_3d(group, px, py, pz, data, selected)

    def _orientation_rings(self, depth_tagged: list[tuple]) -> dict[int, list[float]]:
        """Screen points of each rotating ball's ring, by index in ``depth_tagged``."""
        indices = []
        centers = []
        radii = []
        rot_vecs = []
        for i, (_, _, _, _, px, py, pz, data, kind) in enumerate(depth_tagged):
            if kind in ("sphere", "circle") and data.get("enable_rotation"):
                indices.append(i)
                centers.append((px, py, pz))
                radii.append(float(data["radius"]))
                rot_vecs.append(_rotation_vector(data.get("orientation", 0.0)))
        if not indices:
            return {}
        offsets = _ring_offsets(np.array(radii), np.array(rot_vecs, dtype=np.float64))
        screen = self.project_points_3d(np.array(centers)[:, None, :] + offsets)
        return dict(zip(indices, screen.reshape(len(indices), -1).tolist()))

    def _draw_sphere_3d(
        self,
        group: InstructionGroup,
        sx: float,
        sy: float,
        fp: float,
        data: dict,
        selected: bool,
        ring_points: list[float] | None,
    ) -> None:
        r_phys = float(data["radius"])
        r_px = max(1.5, r_phys * self._scale_3d * fp)
        base_rgba = color_to_rgba(data.get("color"))

        # Main sphere disc
        group.add(Color(*base_rgba))
        group.add(Ellipse(pos=(sx - r_px, sy - r_px), size=(2 * r_px, 2 * r_px)))

        # Specular highlight for 3D depth cue
        hl_r = r_px * 0.36
        hl_rgba = (
            min(1.0, base_rgba[0] * 0.45 + 0.55),
            min(1.0, base_rgba[1] * 0.45 + 0.55),
            min(1.0, base_rgba[2] * 0.45 + 0.55),
            0.55,
        )
        group.add(Color(*hl_rgba))
        group.add(
            Ellipse(
                pos=(sx - r_px * 0.45 - hl_r * 0.5, sy + r_px * 0.25 - hl_r * 0.5),
                size=(hl_r * 1.4, hl_r * 1.1),
            )
        )

        # Orientation meridian ring when rotation is enabled
        if ring_points is not None:
            group.add(Color(0.1, 0.1, 0.1, 0.65))
            group.add(Line(points=ring_points, width=1.1))

        # Outline
        render_type = data.get("render_type")
        is_static = render_type in ("sphere_static", "circle_static")
        group.add(Color(*(SELECTION_COLOR if selected else OUTLINE_COLOR)))
        group.add(
            Line(
                circle=(sx, sy, r_px),
                width=3.0 if selected else (2.0 if is_static else 1.4),
            )
        )

    def _draw_box_3d(
        self,
        group: InstructionGroup,
        px: float,
        py: float,
        pz: float,
        data: dict,
        selected: bool,
    ) -> None:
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
        proj = [self.project_3d(vx, vy, vz) for vx, vy, vz in verts]
        base_r, base_g, base_b, base_a = color_to_rgba(data.get("color"))

        # 6 faces: (v0, v1, v2, v3, outward_normal, shade_factor)
        faces = [
            (4, 5, 6, 7, (0.0, 0.0, 1.0), 1.12),   # +Z top
            (0, 3, 2, 1, (0.0, 0.0, -1.0), 0.65),  # -Z bottom
            (1, 2, 6, 5, (1.0, 0.0, 0.0), 0.95),   # +X right
            (0, 4, 7, 3, (-1.0, 0.0, 0.0), 0.78),  # -X left
            (2, 3, 7, 6, (0.0, 1.0, 0.0), 0.86),   # +Y back
            (0, 1, 5, 4, (0.0, -1.0, 0.0), 0.92),  # -Y front
        ]
        cam_dir = self._cam_dir
        for i0, i1, i2, i3, nrm, shade in faces:
            dot = (
                nrm[0] * cam_dir[0]
                + nrm[1] * cam_dir[1]
                + nrm[2] * cam_dir[2]
            )
            if dot <= 0.0:
                continue
            fr = min(1.0, base_r * shade)
            fg = min(1.0, base_g * shade)
            fb = min(1.0, base_b * shade)
            group.add(Color(fr, fg, fb, base_a))
            p0, p1, p2, p3 = proj[i0], proj[i1], proj[i2], proj[i3]
            group.add(Triangle(points=[p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]]))
            group.add(Triangle(points=[p0[0], p0[1], p2[0], p2[1], p3[0], p3[1]]))

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        group.add(Color(*(SELECTION_COLOR if selected else OUTLINE_COLOR)))
        lw = 2.8 if selected else 1.3
        for a, b in edges:
            group.add(
                Line(
                    points=[proj[a][0], proj[a][1], proj[b][0], proj[b][1]],
                    width=lw,
                )
            )
