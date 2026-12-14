import math

from kivy.clock import Clock
from kivy.metrics import dp
from kivy.uix.label import Label
from kivy.uix.stencilview import StencilView

from physics_sim.core import Force, LayoutRegion
from physics_sim.rendering import KivyRenderer
from physics_sim.scene.geometry import is_click
from physics_sim.textures import EntityTextures
from physics_sim.ui.widgets import BackgroundMixin
from physics_sim.view_styles import ViewStyles

MESSAGE_SECONDS = 4.0
OVERLAY_BG = (32, 38, 44)
ERROR_BG = (192, 57, 43)
OK_BG = (30, 110, 70)


class _OverlayLabel(BackgroundMixin, Label):
    """Small label over the viewport, sized to its text. Hidden when empty."""

    def __init__(self, background_color=OVERLAY_BG, **kwargs):
        super().__init__(
            size_hint=(None, None), font_size=dp(12), color=(1, 1, 1, 1), **kwargs
        )
        self.init_background(background_color, None)
        self.padding = (dp(8), dp(4))
        self.bind(texture_size=self._fit)
        self.opacity = 0

    def _fit(self, *_):
        self.size = (self.texture_size[0], self.texture_size[1])


class ViewportSection(StencilView):
    """Central viewport rendering the physics simulation (2D and 3D)."""

    def __init__(
        self,
        region: LayoutRegion | None = None,
        sim_width: float = 20.0,
        sim_height: float = 10.0,
        sim_depth: float | None = None,
        dimensions: int = 2,
        textures: EntityTextures | None = None,
        view: ViewStyles | None = None,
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
            textures=textures,
            view=view,
        )
        self.canvas.add(self.renderer.instructions)

        self.on_click = None
        self.on_camera_changed = None
        self._orbit_touch = None
        self._orbit_prev: tuple[float, float] | None = None

        self.on_selection_click = None
        self.on_selection_circle = None
        self.on_selection_preview = None
        self._selection_mode = False
        self._select_touch = None
        self._select_start: tuple[float, float] = (0.0, 0.0)
        self._select_radius = 0.0

        self.hint_label = _OverlayLabel()
        self.message_label = _OverlayLabel()
        self.circle_count_label = _OverlayLabel()
        self._message_event = None
        for label in (self.hint_label, self.message_label, self.circle_count_label):
            self.add_widget(label)
            label.bind(size=self._place_overlays)

        self.bind(pos=self._on_geometry, size=self._on_geometry)

    @property
    def region(self) -> LayoutRegion:
        return self.renderer.region

    def _on_geometry(self, *_):
        self.renderer.set_region(self.x, self.y, self.width, self.height)
        self._place_overlays()

    def _place_overlays(self, *_):
        self.hint_label.pos = (
            self.center_x - self.hint_label.width / 2,
            self.top - self.hint_label.height - dp(8),
        )
        self.message_label.pos = (
            self.center_x - self.message_label.width / 2,
            self.y + dp(10),
        )

    # ------------------------------------------------------------------ selection
    @property
    def selection_mode(self) -> bool:
        return self._selection_mode

    @selection_mode.setter
    def selection_mode(self, active: bool) -> None:
        self._selection_mode = bool(active)
        if not self._selection_mode:
            self._end_selection_gesture()

    def _end_selection_gesture(self) -> None:
        self._select_touch = None
        self._select_radius = 0.0
        self.renderer.clear_selection_circle()
        self.circle_count_label.opacity = 0

    def _move_selection_gesture(self, touch) -> None:
        cx, cy = self._select_start
        self._select_radius = math.hypot(float(touch.x) - cx, float(touch.y) - cy)
        if is_click(self._select_radius):
            self.renderer.clear_selection_circle()
            self.circle_count_label.opacity = 0
            return
        self.renderer.show_selection_circle(cx, cy, self._select_radius)
        if self.on_selection_preview:
            count = self.on_selection_preview(cx, cy, self._select_radius)
            label = self.circle_count_label
            label.text = f"+{count}"
            label.pos = (float(touch.x) + dp(10), float(touch.y) + dp(6))
            label.opacity = 1

    def _finish_selection_gesture(self) -> None:
        cx, cy = self._select_start
        radius = self._select_radius
        self._end_selection_gesture()
        if is_click(radius):
            if self.on_selection_click:
                self.on_selection_click(cx, cy)
        elif self.on_selection_circle:
            self.on_selection_circle(cx, cy, radius)

    # ------------------------------------------------------------------ overlay text
    def set_hint(self, text: str) -> None:
        self.hint_label.text = text
        self.hint_label.opacity = 1 if text else 0
        self._place_overlays()

    def show_message(self, text: str, is_error: bool = False) -> None:
        label = self.message_label
        label.text = text
        label.set_background_color(ERROR_BG if is_error else OK_BG)
        label.opacity = 1
        self._place_overlays()
        if self._message_event is not None:
            self._message_event.cancel()
        self._message_event = Clock.schedule_once(self._hide_message, MESSAGE_SECONDS)

    def _hide_message(self, *_):
        self.message_label.opacity = 0
        self._message_event = None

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
        if self._selection_mode:
            if button == "left":
                self._select_touch = touch
                self._select_start = (float(touch.x), float(touch.y))
                self._select_radius = 0.0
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
        if touch is self._select_touch:
            self._move_selection_gesture(touch)
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch is self._orbit_touch:
            touch.ungrab(self)
            self._orbit_touch = None
            self._orbit_prev = None
            return True
        if touch is self._select_touch:
            touch.ungrab(self)
            self._finish_selection_gesture()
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
