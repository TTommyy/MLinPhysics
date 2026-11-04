import math

from kivy.graphics import Color, Ellipse, InstructionGroup, Line, Rectangle, Triangle

from physics_sim.ui.utils import format_number


def _rgb(c: tuple[int, int, int], a: float = 1.0) -> tuple[float, float, float, float]:
    return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, a)


class GridRendererMixin:
    """Mixin for rendering coordinate grid and axis labels in 2D and 3D."""

    _GRID_MAJOR_INTERVAL: int = 2
    _GRID_TARGET_PIXELS: int = 50
    _MINOR_GRID_COLOR: tuple[int, int, int] = (225, 225, 225)
    _MAJOR_GRID_COLOR: tuple[int, int, int] = (190, 190, 190)
    _AXIS_COLOR: tuple[int, int, int] = (100, 100, 100)
    _ORIGIN_COLOR: tuple[int, int, int] = (80, 80, 255)
    _LABEL_COLOR: tuple[int, int, int] = (60, 60, 60)
    _MINOR_GRID_WIDTH: float = 1.0
    _MAJOR_GRID_WIDTH: float = 1.2
    _AXIS_WIDTH: float = 1.6
    _ORIGIN_RADIUS_PX: float = 4.0
    _LABEL_FONT_SIZE: float = 10

    grid_group: InstructionGroup

    def _init_grid_renderer(self) -> None:
        self._grid_cache_key: tuple | str | None = None

    def invalidate_grid(self) -> None:
        """Force the grid (and grid sample points) to be rebuilt."""
        self._grid_cache_key = None
        self._grid_sample_points = None

    def render_grid(self, base_spacing: int = 1) -> None:
        """Render coordinate grid with major/minor lines and labels."""
        if self.region.width <= 0 or self.region.height <= 0:
            return

        if getattr(self, "dimensions", 2) == 3:
            self._render_grid_3d(base_spacing)
            return

        if not self.show_grid:
            if self._grid_cache_key != "hidden_2d":
                self.grid_group.clear()
                self._grid_cache_key = "hidden_2d"
            return

        spacing = self._calculate_grid_spacing(base_spacing)
        key = (
            2,
            float(self.scale),
            float(self.region.left),
            float(self.region.right),
            float(self.region.bottom),
            float(self.region.top),
            float(spacing),
        )
        if key == self._grid_cache_key:
            return
        self._grid_cache_key = key
        self._build_grid_2d(spacing)

    def _render_grid_3d(self, base_spacing: int = 1) -> None:
        spacing = self._calculate_grid_spacing_3d(base_spacing)
        key = (
            3,
            bool(self.show_grid),
            float(self._scale_3d),
            float(self.camera_azimuth),
            float(self.camera_elevation),
            float(self.region.left),
            float(self.region.right),
            float(self.region.bottom),
            float(self.region.top),
            float(self.sim_width),
            float(self.sim_height),
            float(self.sim_depth),
            float(spacing),
        )
        if key == self._grid_cache_key:
            return
        self._grid_cache_key = key
        self._build_grid_3d(spacing)

    def _build_grid_2d(self, spacing: float) -> None:
        group = self.grid_group
        group.clear()

        minor_v, major_v, labels_v = self._collect_vertical_lines(
            spacing, self._GRID_MAJOR_INTERVAL
        )
        minor_h, major_h, labels_h = self._collect_horizontal_lines(
            spacing, self._GRID_MAJOR_INTERVAL
        )

        def add_segments(points: list[tuple[float, float]], color, width) -> None:
            if not points:
                return
            group.add(Color(*_rgb(color)))
            for i in range(0, len(points) - 1, 2):
                (x0, y0), (x1, y1) = points[i], points[i + 1]
                group.add(Line(points=[x0, y0, x1, y1], width=width))

        add_segments(minor_v + minor_h, self._MINOR_GRID_COLOR, self._MINOR_GRID_WIDTH)
        add_segments(major_v + major_h, self._MAJOR_GRID_COLOR, self._MAJOR_GRID_WIDTH)

        screen_x_axis = self.physics_to_screen_x(0)
        screen_y_axis = self.physics_to_screen_y(0)
        axes: list[tuple[float, float]] = []
        if self.region.left <= screen_x_axis <= self.region.right:
            axes += [
                (screen_x_axis, self.region.bottom),
                (screen_x_axis, self.region.top),
            ]
        if self.region.bottom <= screen_y_axis <= self.region.top:
            axes += [
                (self.region.left, screen_y_axis),
                (self.region.right, screen_y_axis),
            ]
        add_segments(axes, self._AXIS_COLOR, self._AXIS_WIDTH)

        if (
            self.region.left <= screen_x_axis <= self.region.right
            and self.region.bottom <= screen_y_axis <= self.region.top
        ):
            r = self._ORIGIN_RADIUS_PX
            group.add(Color(*_rgb(self._ORIGIN_COLOR)))
            group.add(
                Ellipse(pos=(screen_x_axis - r, screen_y_axis - r), size=(2 * r, 2 * r))
            )

        label_color = _rgb(self._LABEL_COLOR)
        group.add(Color(1, 1, 1, 1))
        for text, x, y in labels_v + labels_h:
            texture = self._text_cache.get(
                text, self._LABEL_FONT_SIZE, label_color, True
            )
            group.add(Rectangle(texture=texture, size=texture.size, pos=(x, y)))

    def _build_grid_3d(self, spacing: float) -> None:
        group = self.grid_group
        group.clear()

        w, h, d = self.sim_width, self.sim_height, self.sim_depth
        corners = [
            (0.0, 0.0, 0.0),
            (w, 0.0, 0.0),
            (w, h, 0.0),
            (0.0, h, 0.0),
            (0.0, 0.0, d),
            (w, 0.0, d),
            (w, h, d),
            (0.0, h, d),
        ]
        proj = [self.project_3d(cx, cy, cz) for cx, cy, cz in corners]

        # Shaded floor quad (z = 0)
        p0, p1, p2, p3 = proj[0], proj[1], proj[2], proj[3]
        group.add(Color(0.985, 0.985, 0.992, 1.0))
        group.add(Triangle(points=[p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]]))
        group.add(Triangle(points=[p0[0], p0[1], p2[0], p2[1], p3[0], p3[1]]))

        if self.show_grid:
            # Ground plane grid lines (z = 0)
            nx = int(math.floor(w / spacing))
            ny = int(math.floor(h / spacing))

            for ix in range(1, nx + 1):
                xv = ix * spacing
                if xv >= w - 1e-6:
                    continue
                is_maj = self._is_major(xv, spacing, self._GRID_MAJOR_INTERVAL)
                col = self._MAJOR_GRID_COLOR if is_maj else self._MINOR_GRID_COLOR
                lw = 1.15 if is_maj else 0.85
                sx0, sy0, _, _ = self.project_3d(xv, 0.0, 0.0)
                sx1, sy1, _, _ = self.project_3d(xv, h, 0.0)
                group.add(Color(*_rgb(col)))
                group.add(Line(points=[sx0, sy0, sx1, sy1], width=lw))

            for iy in range(1, ny + 1):
                yv = iy * spacing
                if yv >= h - 1e-6:
                    continue
                is_maj = self._is_major(yv, spacing, self._GRID_MAJOR_INTERVAL)
                col = self._MAJOR_GRID_COLOR if is_maj else self._MINOR_GRID_COLOR
                lw = 1.15 if is_maj else 0.85
                sx0, sy0, _, _ = self.project_3d(0.0, yv, 0.0)
                sx1, sy1, _, _ = self.project_3d(w, yv, 0.0)
                group.add(Color(*_rgb(col)))
                group.add(Line(points=[sx0, sy0, sx1, sy1], width=lw))

        # 3D Bounding Box Wireframe (12 edges)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
            (4, 5), (5, 6), (6, 7), (7, 4),  # top
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
        ]
        # Determine furthest corner to style back edges lighter
        depths = [p[2] for p in proj]
        max_depth_idx = int(max(range(8), key=lambda k: depths[k]))

        for a, b in edges:
            is_back = a == max_depth_idx or b == max_depth_idx
            if is_back:
                group.add(Color(0.68, 0.70, 0.75, 0.85))
                group.add(
                    Line(
                        points=[proj[a][0], proj[a][1], proj[b][0], proj[b][1]],
                        width=1.0,
                    )
                )
            else:
                group.add(Color(0.38, 0.40, 0.46, 1.0))
                group.add(
                    Line(
                        points=[proj[a][0], proj[a][1], proj[b][0], proj[b][1]],
                        width=1.3,
                    )
                )

        if not self.show_grid:
            return

        # Colored X, Y, Z axes at origin (0, 0, 0)
        ox, oy, _, _ = proj[0]
        xx, xy, _, _ = proj[1]
        yx, yy, _, _ = proj[3]
        zx, zy, _, _ = proj[4]

        group.add(Color(0.82, 0.22, 0.22, 1.0))
        group.add(Line(points=[ox, oy, xx, xy], width=2.0))
        group.add(Color(0.18, 0.65, 0.30, 1.0))
        group.add(Line(points=[ox, oy, yx, yy], width=2.0))
        group.add(Color(0.20, 0.38, 0.85, 1.0))
        group.add(Line(points=[ox, oy, zx, zy], width=2.0))

        r = self._ORIGIN_RADIUS_PX
        group.add(Color(*_rgb(self._ORIGIN_COLOR)))
        group.add(Ellipse(pos=(ox - r, oy - r), size=(2 * r, 2 * r)))

        # Axis labels ("X", "Y", "Z") and endpoint dimensions
        axis_labels = [
            (f"X ({format_number(w)})", xx + 4, xy - 6, (0.75, 0.15, 0.15, 1.0)),
            (f"Y ({format_number(h)})", yx + 4, yy + 2, (0.12, 0.55, 0.22, 1.0)),
            (f"Z ({format_number(d)})", zx - 18, zy + 4, (0.15, 0.30, 0.78, 1.0)),
        ]
        group.add(Color(1, 1, 1, 1))
        for text, lx, ly, col in axis_labels:
            texture = self._text_cache.get(text, self._LABEL_FONT_SIZE + 1, col, True)
            group.add(Rectangle(texture=texture, size=texture.size, pos=(lx, ly)))

    def _calculate_grid_spacing_3d(self, base_spacing: float) -> float:
        pixels_per_unit = max(getattr(self, "_scale_3d", 10.0), 1e-9)
        ideal_spacing = self._GRID_TARGET_PIXELS / pixels_per_unit
        magnitude = 10 ** math.floor(math.log10(ideal_spacing))
        normalized = ideal_spacing / magnitude
        if normalized < 1.5:
            nice_spacing = 1 * magnitude
        elif normalized < 3.5:
            nice_spacing = 2 * magnitude
        elif normalized < 7.5:
            nice_spacing = 5 * magnitude
        else:
            nice_spacing = 10 * magnitude
        return max(nice_spacing, base_spacing)

    def _calculate_grid_spacing(self, base_spacing: float) -> float:
        """Calculate adaptive grid spacing based on zoom level."""
        pixels_per_unit = max(self.scale, 1e-9)
        ideal_spacing = self._GRID_TARGET_PIXELS / pixels_per_unit
        magnitude = 10 ** math.floor(math.log10(ideal_spacing))
        normalized = ideal_spacing / magnitude

        if normalized < 1.5:
            nice_spacing = 1 * magnitude
        elif normalized < 3.5:
            nice_spacing = 2 * magnitude
        elif normalized < 7.5:
            nice_spacing = 5 * magnitude
        else:
            nice_spacing = 10 * magnitude

        return max(nice_spacing, base_spacing)

    @staticmethod
    def _is_major(value: float, spacing: float, major_interval: int) -> bool:
        step = spacing * major_interval
        ratio = value / step
        return abs(ratio - round(ratio)) < 1e-6

    def _collect_vertical_lines(self, spacing: float, major_interval: int):
        minor_lines: list[tuple[float, float]] = []
        major_lines: list[tuple[float, float]] = []
        labels: list[tuple[str, float, float]] = []

        i_min = math.floor(self.screen_to_physics_x(self.region.left) / spacing)
        i_max = math.ceil(self.screen_to_physics_x(self.region.right) / spacing)
        screen_y_axis = self.physics_to_screen_y(0)
        axis_visible = self.region.bottom <= screen_y_axis <= self.region.top

        for i in range(i_min, i_max + 1):
            x = i * spacing
            screen_x = self.physics_to_screen_x(x)
            if not (self.region.left <= screen_x <= self.region.right) or i == 0:
                continue
            if self._is_major(x, spacing, major_interval):
                major_lines += [
                    (screen_x, self.region.bottom),
                    (screen_x, self.region.top),
                ]
                label_y = screen_y_axis - 16 if axis_visible else self.region.bottom + 4
                label_y = max(label_y, self.region.bottom + 2)
                labels.append((format_number(x), screen_x + 2, label_y))
            else:
                minor_lines += [
                    (screen_x, self.region.bottom),
                    (screen_x, self.region.top),
                ]
        return minor_lines, major_lines, labels

    def _collect_horizontal_lines(self, spacing: float, major_interval: int):
        minor_lines: list[tuple[float, float]] = []
        major_lines: list[tuple[float, float]] = []
        labels: list[tuple[str, float, float]] = []

        j_min = math.floor(self.screen_to_physics_y(self.region.bottom) / spacing)
        j_max = math.ceil(self.screen_to_physics_y(self.region.top) / spacing)
        screen_x_axis = self.physics_to_screen_x(0)
        axis_visible = self.region.left <= screen_x_axis <= self.region.right

        for j in range(j_min, j_max + 1):
            y = j * spacing
            screen_y = self.physics_to_screen_y(y)
            if not (self.region.bottom <= screen_y <= self.region.top) or j == 0:
                continue
            if self._is_major(y, spacing, major_interval):
                major_lines += [
                    (self.region.left, screen_y),
                    (self.region.right, screen_y),
                ]
                label_x = screen_x_axis + 4 if axis_visible else self.region.left + 4
                labels.append((format_number(y), label_x, screen_y + 2))
            else:
                minor_lines += [
                    (self.region.left, screen_y),
                    (self.region.right, screen_y),
                ]
        return minor_lines, major_lines, labels

    def get_grid_sample_points(
        self, include_minor: bool = True, custom_spacing: float | None = None
    ) -> list[tuple[float, ...]]:
        if self._grid_sample_points:
            return self._grid_sample_points
        if self.region.width <= 0 or self.region.height <= 0:
            return []

        if getattr(self, "dimensions", 2) == 3:
            nx, ny, nz = 5, 4, 4
            xs = [self.sim_width * (i + 0.5) / nx for i in range(nx)]
            ys = [self.sim_height * (j + 0.5) / ny for j in range(ny)]
            zs = [self.sim_depth * (k + 0.5) / nz for k in range(nz)]
            points_3d = [(x, y, z) for x in xs for y in ys for z in zs]
            self._grid_sample_points = points_3d
            return points_3d

        spacing = (
            max(self._calculate_grid_spacing(1), custom_spacing)
            if custom_spacing is not None
            else self._calculate_grid_spacing(1)
        )
        major_interval = self._GRID_MAJOR_INTERVAL

        i_min = math.ceil(self.screen_to_physics_x(self.region.left) / spacing)
        i_max = math.floor(self.screen_to_physics_x(self.region.right) / spacing)
        j_min = math.ceil(self.screen_to_physics_y(self.region.bottom) / spacing)
        j_max = math.floor(self.screen_to_physics_y(self.region.top) / spacing)

        points: list[tuple[float, float]] = []
        for i in range(i_min, i_max + 1):
            x = i * spacing
            if not include_minor and not self._is_major(x, spacing, major_interval):
                continue
            for j in range(j_min, j_max + 1):
                y = j * spacing
                if not include_minor and not self._is_major(y, spacing, major_interval):
                    continue
                points.append((x, y))

        self._grid_sample_points = points
        return points
