import logging
import math
from typing import Any

import numpy as np
from kivy.graphics import Color, InstructionGroup, Line, Rectangle, Triangle

from physics_sim.ui.utils import color_to_rgba, format_numbers_in_text

logger = logging.getLogger(__name__)


class ForcesRendererMixin:
    """Mixin for rendering force vector fields and overlays in 2D and 3D."""

    forces_group: InstructionGroup

    def _init_forces_renderer(self) -> None:
        self._force_field_include_minor: bool = True
        self._force_field_spacing_override: float | None = None
        self._forces_cache_key: tuple | None = None

    def set_force_field_sampling(
        self, include_minor: bool = True, custom_spacing: float | None = None
    ) -> None:
        self._force_field_include_minor = include_minor
        self._force_field_spacing_override = custom_spacing
        self._grid_sample_points = None
        self.invalidate_forces()

    def invalidate_forces(self) -> None:
        self._forces_cache_key = None

    def clear_forces(self) -> None:
        self.forces_group.clear()
        self._forces_cache_key = None

    def _draw_vector_field(
        self, sample_points: np.ndarray, vectors: np.ndarray, spacing: float
    ) -> None:
        if sample_points.size == 0 or vectors.size == 0:
            return
        mags = np.linalg.norm(vectors, axis=1)
        nz = mags > 1e-9
        if not np.any(nz):
            return

        p95 = float(np.percentile(mags[nz], 95))
        scale_ref = p95 if p95 > 1e-9 else float(np.max(mags[nz]))
        if scale_ref <= 1e-9:
            return

        max_len_phys = 0.7 * spacing
        group = self.forces_group
        is_3d = sample_points.shape[1] == 3 and getattr(self, "dimensions", 2) == 3

        group.add(Color(60 / 255, 130 / 255, 200 / 255, 0.85))
        for pt, vec, mag in zip(sample_points, vectors, mags):
            if mag <= 1e-9:
                continue
            length_phys = min(max_len_phys, (mag / scale_ref) * max_len_phys)
            if length_phys <= 1e-6:
                continue

            unit = vec / mag
            end_pt = pt + unit * length_phys

            if is_3d:
                sx, sy, _, _ = self.project_3d(
                    float(pt[0]), float(pt[1]), float(pt[2])
                )
                ex, ey, _, _ = self.project_3d(
                    float(end_pt[0]), float(end_pt[1]), float(end_pt[2])
                )
            else:
                sx = self.physics_to_screen_x(float(pt[0]))
                sy = self.physics_to_screen_y(float(pt[1]))
                ex = self.physics_to_screen_x(float(end_pt[0]))
                ey = self.physics_to_screen_y(float(end_pt[1]))

            dx_px = ex - sx
            dy_px = ey - sy
            length_px = math.hypot(dx_px, dy_px)
            if length_px <= 1.0:
                continue

            ux_px = dx_px / length_px
            uy_px = dy_px / length_px
            group.add(Line(points=[sx, sy, ex, ey], width=1.2))
            head_len = min(8.0, max(4.0, 0.25 * length_px))
            head_w = min(6.0, max(3.0, 0.18 * length_px))
            bx, by = ex - ux_px * head_len, ey - uy_px * head_len
            ox, oy = -uy_px * (head_w * 0.5), ux_px * (head_w * 0.5)
            group.add(
                Triangle(points=[ex, ey, bx + ox, by + oy, bx - ox, by - oy])
            )

    def _draw_overlays(self, overlays: list[dict[str, Any]]) -> None:
        group = self.forces_group
        is_3d_mode = getattr(self, "dimensions", 2) == 3

        for item in overlays:
            kind = item.get("kind")
            pos = item.get("position")
            if not isinstance(pos, (list, tuple, np.ndarray)) or len(pos) < 2:
                continue

            if is_3d_mode and len(pos) >= 3:
                sx, sy, _, fp = self.project_3d(
                    float(pos[0]), float(pos[1]), float(pos[2])
                )
                px_scale = self._scale_3d * fp
            else:
                sx = self.physics_to_screen_x(float(pos[0]))
                sy = self.physics_to_screen_y(float(pos[1]))
                px_scale = self.scale

            if kind == "circle":
                r = float(item["radius"]) * px_scale
                group.add(Color(*color_to_rgba(item.get("color", (80, 80, 80)))))
                group.add(Line(circle=(sx, sy, max(r, 1.0)), width=1.5))
            elif kind == "text":
                text = format_numbers_in_text(str(item.get("text", "")))
                color = color_to_rgba(item.get("color", (30, 30, 30)))
                size = float(item.get("size", 10)) + 2
                texture = self._text_cache.get(text, size, color, True)
                group.add(Color(1, 1, 1, 1))
                group.add(
                    Rectangle(texture=texture, size=texture.size, pos=(sx, sy))
                )
            elif kind == "dashed_circle":
                radius_px = float(item["radius"]) * px_scale
                group.add(Color(*color_to_rgba(item.get("color", (80, 80, 80)))))
                segments = 64
                for i in range(0, segments, 2):
                    a0 = (2 * math.pi * i) / segments
                    a1 = (2 * math.pi * (i + 1)) / segments
                    group.add(
                        Line(
                            points=[
                                sx + radius_px * math.cos(a0),
                                sy + radius_px * math.sin(a0),
                                sx + radius_px * math.cos(a1),
                                sy + radius_px * math.sin(a1),
                            ],
                            width=1.5,
                        )
                    )

    def _field_spacing(self) -> float:
        spacing = self._force_field_spacing_override
        if spacing is None:
            if getattr(self, "dimensions", 2) == 3:
                spacing = self._calculate_grid_spacing_3d(1)
            else:
                spacing = self._calculate_grid_spacing(1)
        return spacing

    def render_forces(self, forces: list) -> None:
        """Render forces by querying them directly (no engine involved)."""
        if not getattr(self, "show_forces", False):
            self.clear_forces()
            return
        points_list = self.get_grid_sample_points(
            include_minor=self._force_field_include_minor,
            custom_spacing=self._force_field_spacing_override,
        )
        if not points_list:
            return
        sample_points = np.asarray(points_list, dtype=np.float64)
        accumulated = np.zeros_like(sample_points)
        overlays: list[dict[str, Any]] = []
        for f in forces:
            try:
                rd = f.get_render_data(sample_points)
            except Exception as e:
                logger.warning("Force %s get_render_data failed: %s", f.name, e)
                rd = {}
            if not isinstance(rd, dict):
                continue
            vf = rd.get("vector_field")
            if isinstance(vf, np.ndarray) and vf.shape == accumulated.shape:
                accumulated += vf
            ov = rd.get("overlays")
            if isinstance(ov, list):
                overlays.extend(ov)
        self.forces_group.clear()
        self._forces_cache_key = None
        self._draw_vector_field(sample_points, accumulated, self._field_spacing())
        if overlays:
            self._draw_overlays(overlays)

    def render_forces_data(self, data: dict | None) -> None:
        """Render precomputed engine force data (vector field + overlays)."""
        if not self.show_forces or not data:
            if self._forces_cache_key is not None or len(self.forces_group.children):
                self.clear_forces()
            return

        dims = getattr(self, "dimensions", 2)
        key = (
            id(data),
            dims,
            float(self.scale),
            float(getattr(self, "_scale_3d", 1.0)),
            float(getattr(self, "camera_azimuth", 0.0)),
            float(getattr(self, "camera_elevation", 0.0)),
            float(self.region.left),
            float(self.region.bottom),
            float(self.region.width),
            float(self.region.height),
        )
        if key == self._forces_cache_key:
            return
        self._forces_cache_key = key
        self.forces_group.clear()

        vectors = data.get("vector_field")
        overlays = data.get("overlays", [])
        points_list = self.get_grid_sample_points()
        if points_list:
            sample_points = np.asarray(points_list, dtype=np.float64)
            if isinstance(vectors, np.ndarray) and vectors.shape == sample_points.shape:
                self._draw_vector_field(sample_points, vectors, self._field_spacing())
        if isinstance(overlays, list) and overlays:
            self._draw_overlays(overlays)
