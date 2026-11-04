from kivy.uix.stencilview import StencilView

from physics_sim.core import Force, LayoutRegion
from physics_sim.rendering import KivyRenderer


class ViewportSection(StencilView):
    """Central viewport rendering the physics simulation (2D and 3D)."""

    def __init__(
        self,
        region: LayoutRegion | None = None,
        sim_width: float = 20.0,
        sim_height: float = 10.0,
        sim_depth: float | None = None,
        dimensions: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        region = region or LayoutRegion(0, 0, 100, 100)
        if region.width > 0 and region.height > 0:
            self.pos = (region.x, region.y)
            self.size = (region.width, region.height)

        self.renderer = KivyRenderer(
            region=LayoutRegion(
                int(self.x), int(self.y), int(self.width), int(self.height)
            ),
            sim_width=sim_width,
            sim_height=sim_height,
            sim_depth=sim_depth,
            dimensions=dimensions,
        )
        self.canvas.add(self.renderer.instructions)

        self.on_click = None
        self.on_camera_changed = None
        self._orbit_touch = None
        self._orbit_prev: tuple[float, float] | None = None
        self.bind(pos=self._on_geometry, size=self._on_geometry)

    @property
    def region(self) -> LayoutRegion:
        return self.renderer.region

    def _on_geometry(self, *_):
        self.renderer.set_region(self.x, self.y, self.width, self.height)

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        button = getattr(touch, "button", "left") or "left"
        if button.startswith("scroll"):
            if self.renderer.dimensions == 3:
                factor = 1.1 if button == "scrolldown" else (1.0 / 1.1)
                self.renderer.zoom_camera(factor)
                if self.on_camera_changed:
                    self.on_camera_changed()
                return True
            return super().on_touch_down(touch)
        if self.renderer.dimensions == 3 and button in ("right", "middle"):
            self._orbit_touch = touch
            self._orbit_prev = (float(touch.x), float(touch.y))
            touch.grab(self)
            return True
        if self.on_click:
            self.on_click(touch.x, touch.y, button)
        return True

    def on_touch_move(self, touch):
        if touch is self._orbit_touch and self._orbit_prev is not None:
            dx = float(touch.x) - self._orbit_prev[0]
            dy = float(touch.y) - self._orbit_prev[1]
            self._orbit_prev = (float(touch.x), float(touch.y))
            self.renderer.orbit_camera(-dx * 0.008, -dy * 0.008)
            if self.on_camera_changed:
                self.on_camera_changed()
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch is self._orbit_touch:
            touch.ungrab(self)
            self._orbit_touch = None
            self._orbit_prev = None
            return True
        return super().on_touch_up(touch)

    def on_draw(self):
        pass

    def render_with_data(
        self, render_data: list[dict], forces: list[Force] | None = None
    ):
        """Render grid and simulation entities from engine data dicts."""
        self.renderer.render_grid()
        self.renderer.render_entities(render_data)

    def on_update(self, delta_time: float):
        pass


__all__: list[str] = ["ViewportSection"]
