import math

import numpy as np
from kivy.base import EventLoop
from kivy.graphics import Color, Ellipse, InstructionGroup, Line, Rectangle

from physics_sim.core import LayoutRegion, Renderer
from physics_sim.textures import EntityTextures
from physics_sim.view_styles import ViewStyles

from ._forces_renderer_mixin import ForcesRendererMixin
from ._grid_renderer_mixin import GridRendererMixin
from ._pause_manager_mixin import PauseManagerMixin
from ._shape_renderer_mixin import ShapeRendererMixin
from ._text_cache import TextTextureCache

VIEWPORT_BG_COLOR = (0.95, 0.95, 0.96, 1.0)
SIM_AREA_BG_COLOR = (1.0, 1.0, 1.0, 1.0)
SIM_AREA_BORDER_COLOR = (0.55, 0.55, 0.58, 1.0)
SELECTING_BORDER_COLOR = (1.0, 0.85, 0.0, 1.0)
SELECTION_CIRCLE_COLOR = (0.66, 0.56, 0.0, 1.0)


class KivyRenderer(
    ShapeRendererMixin,
    GridRendererMixin,
    ForcesRendererMixin,
    PauseManagerMixin,
    Renderer,
):
    """Canvas-based renderer for Kivy supporting both 2D and 3D simulations."""

    def __init__(
        self,
        region: LayoutRegion,
        sim_width: float,
        sim_height: float,
        sim_depth: float | None = None,
        dimensions: int = 2,
        textures: EntityTextures | None = None,
        view: ViewStyles | None = None,
    ):
        EventLoop.ensure_window()
        Renderer.__init__(
            self,
            max(region.width, 1),
            max(region.height, 1),
            sim_width,
            sim_height,
            sim_depth=sim_depth,
            dimensions=dimensions,
        )
        self.region = LayoutRegion(region.x, region.y, region.width, region.height)
        self.sim_width = float(sim_width)
        self.sim_height = float(sim_height)
        self.sim_depth = float(sim_depth if sim_depth is not None else sim_height)
        self._paused = False
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._text_cache = TextTextureCache()

        # 3D camera state (world +Z is up)
        self.camera_azimuth: float = math.radians(-62.0)
        self.camera_elevation: float = math.radians(24.0)
        self.camera_zoom: float = 1.0
        self._cam_u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._cam_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._cam_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._cam_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        self._cam_dist: float = 30.0
        self._scale_3d: float = 10.0
        self._projected_box_bounds: tuple[float, float, float, float] = (0, 0, 0, 0)

        self.instructions = InstructionGroup()
        self.background_group = InstructionGroup()
        self.below_grid_group = InstructionGroup()
        self.grid_group = InstructionGroup()
        self.forces_group = InstructionGroup()
        self.labels_group = InstructionGroup()
        self.entities_group = InstructionGroup()
        self.legend_group = InstructionGroup()
        self.selection_group = InstructionGroup()
        self._selecting = False
        self._selection_circle: tuple[float, float, float] | None = None
        for group in (
            self.background_group,
            self.below_grid_group,
            self.grid_group,
            self.forces_group,
            self.labels_group,
            self.entities_group,
            self.legend_group,
            self.selection_group,
        ):
            self.instructions.add(group)

        self._bg_color = Color(*VIEWPORT_BG_COLOR)
        self._bg_rect = Rectangle()
        self._sim_color = Color(*SIM_AREA_BG_COLOR)
        self._sim_rect = Rectangle()
        self._sim_border_color = Color(*SIM_AREA_BORDER_COLOR)
        self._sim_border = Line(rectangle=(0, 0, 0, 0), width=1.2)

        self._init_shape_renderer(textures or EntityTextures())
        view = view or ViewStyles()
        self._init_grid_renderer(view.grid)
        self._init_forces_renderer(view.forces)
        self._rebuild_background_instructions()
        self.set_region(region.x, region.y, region.width, region.height)

    def _rebuild_background_instructions(self) -> None:
        self.background_group.clear()
        self.background_group.add(self._bg_color)
        self.background_group.add(self._bg_rect)
        if self.dimensions == 2:
            self.background_group.add(self._sim_color)
            self.background_group.add(self._sim_rect)
            self.background_group.add(self._sim_border_color)
            self.background_group.add(self._sim_border)

    # ------------------------------------------------------------------ 3D camera & projection
    def _update_camera_basis(self) -> None:
        az = self.camera_azimuth
        el = self.camera_elevation
        cos_el = math.cos(el)
        sin_el = math.sin(el)
        cos_az = math.cos(az)
        sin_az = math.sin(az)

        # Direction from world center toward camera
        d_cam = np.array(
            [cos_el * cos_az, cos_el * sin_az, sin_el], dtype=np.float64
        )
        # View vector (from camera toward target; larger z_cam = further away)
        w = -d_cam
        # Screen right
        u = np.array([-sin_az, cos_az, 0.0], dtype=np.float64)
        # Screen up (world +Z projects upward)
        v = np.array(
            [-sin_el * cos_az, -sin_el * sin_az, cos_el], dtype=np.float64
        )

        self._cam_dir = d_cam
        self._cam_w = w
        self._cam_u = u
        self._cam_v = v

        diag = math.sqrt(
            self.sim_width**2 + self.sim_height**2 + self.sim_depth**2
        )
        self._cam_dist = max(1.5 * diag, 1.0)

        if self.region.width <= 0 or self.region.height <= 0:
            self._scale_3d = 1.0
            self._projected_box_bounds = (0.0, 0.0, 0.0, 0.0)
            return

        corners = self._world_box_corners()
        center = self._world_center()
        max_x = 1e-6
        max_y = 1e-6
        for cx, cy, cz in corners:
            dx = cx - center[0]
            dy = cy - center[1]
            dz = cz - center[2]
            xc = dx * u[0] + dy * u[1] + dz * u[2]
            yc = dx * v[0] + dy * v[1] + dz * v[2]
            zc = dx * w[0] + dy * w[1] + dz * w[2]
            fp = self._cam_dist / max(self._cam_dist + zc, 0.25 * self._cam_dist)
            max_x = max(max_x, abs(xc * fp))
            max_y = max(max_y, abs(yc * fp))

        base_scale = min(
            (0.43 * self.region.width) / max_x,
            (0.43 * self.region.height) / max_y,
        )
        self._scale_3d = max(1e-3, base_scale * self.camera_zoom)

        proj_xs = []
        proj_ys = []
        for cx, cy, cz in corners:
            sx, sy, _, _ = self.project_3d(cx, cy, cz)
            proj_xs.append(sx)
            proj_ys.append(sy)
        self._projected_box_bounds = (
            min(proj_xs),
            max(proj_xs),
            min(proj_ys),
            max(proj_ys),
        )

    def _world_center(self) -> tuple[float, float, float]:
        return (
            0.5 * self.sim_width,
            0.5 * self.sim_height,
            0.5 * self.sim_depth,
        )

    def _world_box_corners(self) -> list[tuple[float, float, float]]:
        w, h, d = self.sim_width, self.sim_height, self.sim_depth
        return [
            (0.0, 0.0, 0.0),
            (w, 0.0, 0.0),
            (w, h, 0.0),
            (0.0, h, 0.0),
            (0.0, 0.0, d),
            (w, 0.0, d),
            (w, h, d),
            (0.0, h, d),
        ]

    def project_3d(
        self, x: float, y: float, z: float
    ) -> tuple[float, float, float, float]:
        """Project a 3D physics coordinate to (screen_x, screen_y, cam_depth, persp_factor)."""
        cx, cy, cz = self._world_center()
        dx = x - cx
        dy = y - cy
        dz = z - cz
        u = self._cam_u
        v = self._cam_v
        w = self._cam_w
        xc = dx * u[0] + dy * u[1] + dz * u[2]
        yc = dx * v[0] + dy * v[1] + dz * v[2]
        zc = dx * w[0] + dy * w[1] + dz * w[2]
        fp = self._cam_dist / max(self._cam_dist + zc, 0.25 * self._cam_dist)
        sx = self.region.center_x + xc * fp * self._scale_3d
        sy = self.region.center_y + yc * fp * self._scale_3d
        return sx, sy, zc, fp

    def project_points_3d(self, points: np.ndarray) -> np.ndarray:
        """``project_3d`` for many points at once: shape (..., 3) in, (..., 4) out."""
        rel = points - np.array(self._world_center())
        depth = rel @ self._cam_w
        factor = self._cam_dist / np.maximum(
            self._cam_dist + depth, 0.25 * self._cam_dist
        )
        scale = factor * self._scale_3d
        return np.stack(
            [
                self.region.center_x + (rel @ self._cam_u) * scale,
                self.region.center_y + (rel @ self._cam_v) * scale,
                depth,
                factor,
            ],
            axis=-1,
        )

    def screen_to_physics_3d(
        self, sx: float, sy: float, clamp_to_bounds: bool = True
    ) -> np.ndarray | None:
        """Unproject a 2D screen point onto the mid-depth plane in 3D world space.

        Returns ``None`` if ``clamp_to_bounds`` is True and the screen point lies
        outside the projected 3D simulation box.
        """
        if clamp_to_bounds:
            min_sx, max_sx, min_sy, max_sy = self._projected_box_bounds
            if not (min_sx <= sx <= max_sx and min_sy <= sy <= max_sy):
                return None

        s = max(self._scale_3d, 1e-9)
        xc = (sx - self.region.center_x) / s
        yc = (sy - self.region.center_y) / s
        center = np.array(self._world_center(), dtype=np.float64)
        pos = center + xc * self._cam_u + yc * self._cam_v
        if clamp_to_bounds:
            margin = 1e-3
            pos[0] = float(np.clip(pos[0], margin, max(margin, self.sim_width - margin)))
            pos[1] = float(np.clip(pos[1], margin, max(margin, self.sim_height - margin)))
            pos[2] = float(np.clip(pos[2], margin, max(margin, self.sim_depth - margin)))
        return pos

    def orbit_camera(self, d_azimuth: float, d_elevation: float) -> None:
        """Rotate the 3D orbit camera by radian deltas."""
        self.camera_azimuth += float(d_azimuth)
        max_el = math.radians(82.0)
        self.camera_elevation = max(
            -max_el, min(max_el, self.camera_elevation + float(d_elevation))
        )
        self._update_camera_basis()
        self.invalidate_grid()

    def zoom_camera(self, factor: float) -> None:
        """Zoom the 3D camera by a multiplicative factor."""
        self.camera_zoom = max(0.35, min(3.5, self.camera_zoom * float(factor)))
        self._update_camera_basis()
        self.invalidate_grid()

    def set_dimensions(
        self,
        dimensions: int,
        sim_width: float | None = None,
        sim_height: float | None = None,
        sim_depth: float | None = None,
    ) -> None:
        """Switch renderer between 2D and 3D modes."""
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported renderer dimensions: {dimensions}")
        self.dimensions = int(dimensions)
        if sim_width is not None:
            self.sim_width = float(sim_width)
        if sim_height is not None:
            self.sim_height = float(sim_height)
        if sim_depth is not None:
            self.sim_depth = float(sim_depth)

        self.clear()
        self._rebuild_background_instructions()
        self.set_region(
            self.region.x, self.region.y, self.region.width, self.region.height
        )

    # ------------------------------------------------------------------ geometry
    def set_region(self, x: float, y: float, width: float, height: float) -> None:
        """Update the on-screen region of the viewport (e.g. on resize)."""
        self.region = LayoutRegion(int(x), int(y), int(width), int(height))
        self.screen_width = self.region.width
        self.screen_height = self.region.height
        if self.region.width > 0 and self.region.height > 0:
            self.scale = min(
                self.region.width / self.sim_width,
                self.region.height / self.sim_height,
            )
        else:
            self.scale = 1.0

        self._offset_x = max(
            0.0, (self.region.width - self.sim_width * self.scale) / 2
        )
        self._offset_y = max(
            0.0, (self.region.height - self.sim_height * self.scale) / 2
        )

        self._bg_rect.pos = (self.region.x, self.region.y)
        self._bg_rect.size = (self.region.width, self.region.height)
        if self.dimensions == 2:
            sx, sy = self.physics_to_screen_x(0), self.physics_to_screen_y(0)
            sw, sh = self.sim_width * self.scale, self.sim_height * self.scale
            self._sim_rect.pos = (sx, sy)
            self._sim_rect.size = (sw, sh)
            self._sim_border.rectangle = (sx, sy, sw, sh)
        else:
            self._update_camera_basis()

        self.invalidate_grid()
        self._rebuild_selection_group()

    @property
    def sim_bounds(self) -> np.ndarray:
        return np.array([self.sim_width, self.sim_height, self.sim_depth][: self.dimensions])

    @property
    def pixels_per_unit(self) -> float:
        """Pixels per unit of length, in 3D at the middle of the box."""
        return self._scale_3d if self.dimensions == 3 else self.scale

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        """Screen positions (..., 2) of 2D or 3D physics points (..., d)."""
        if self.dimensions == 3:
            return self.project_points_3d(points)[..., :2]
        x, y = points[..., 0], points[..., 1]
        return np.stack([self.physics_to_screen_x(x), self.physics_to_screen_y(y)], axis=-1)

    def physics_to_screen_x(self, x: float) -> float:
        """Convert physics X coordinate to screen coordinate."""
        return self.region.left + self._offset_x + (x * self.scale)

    def physics_to_screen_y(self, y: float) -> float:
        """Convert physics Y coordinate to screen coordinate (Y grows upward)."""
        return self.region.bottom + self._offset_y + (y * self.scale)

    def screen_to_physics_x(self, x: float) -> float:
        """Convert screen X coordinate to physics coordinate."""
        return (x - self.region.left - self._offset_x) / self.scale

    def screen_to_physics_y(self, y: float) -> float:
        """Convert screen Y coordinate to physics coordinate."""
        return (y - self.region.bottom - self._offset_y) / self.scale

    def contains_screen_point(self, x: float, y: float) -> bool:
        return (
            self.region.left <= x <= self.region.right
            and self.region.bottom <= y <= self.region.top
        )

    def entity_screen_positions(
        self, render_data: list[dict]
    ) -> list[tuple[str, float, float]]:
        """Screen position of each entity's center, as ``(id, x, y)``."""
        positions: list[tuple[str, float, float]] = []
        for data in render_data:
            pos = data["position"]
            if self.dimensions == 3:
                sx, sy, _, _ = self.project_3d(
                    float(pos[0]), float(pos[1]), float(pos[2])
                )
            else:
                sx = self.physics_to_screen_x(float(pos[0]))
                sy = self.physics_to_screen_y(float(pos[1]))
            positions.append((data["id"], sx, sy))
        return positions

    # ------------------------------------------------------------------ selection overlay
    def set_selecting(self, active: bool) -> None:
        self._selecting = bool(active)
        self._rebuild_selection_group()

    def show_selection_circle(self, cx: float, cy: float, radius: float) -> None:
        self._selection_circle = (float(cx), float(cy), float(radius))
        self._rebuild_selection_group()

    def clear_selection_circle(self) -> None:
        self._selection_circle = None
        self._rebuild_selection_group()

    def _rebuild_selection_group(self) -> None:
        group = self.selection_group
        group.clear()
        if self._selecting:
            region = self.region
            group.add(Color(*SELECTING_BORDER_COLOR))
            group.add(
                Line(
                    rectangle=(
                        region.x + 1,
                        region.y + 1,
                        region.width - 2,
                        region.height - 2,
                    ),
                    width=2.0,
                )
            )
        if self._selection_circle is not None:
            cx, cy, radius = self._selection_circle
            group.add(Color(1.0, 0.85, 0.0, 0.14))
            group.add(Ellipse(pos=(cx - radius, cy - radius), size=(2 * radius, 2 * radius)))
            group.add(Color(*SELECTION_CIRCLE_COLOR))
            group.add(Line(circle=(cx, cy, radius), width=1.6))

    # ------------------------------------------------------------------ toggles
    def toggle_grid(self) -> None:
        super().toggle_grid()
        self.invalidate_grid()

    def toggle_forces(self) -> None:
        super().toggle_forces()
        if not self.show_forces:
            self.clear_forces()

    # ------------------------------------------------------------------ drawing
    def clear(self) -> None:
        """Clear all dynamic drawing (grid, forces, entities)."""
        self.clear_grid()
        self.clear_forces()
        self.clear_entities()

    def render_ui(self, ui_elements: list) -> None:
        """UI elements are regular Kivy widgets and render themselves."""
        pass
