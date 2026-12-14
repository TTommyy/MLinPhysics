from collections.abc import Callable

from kivy.metrics import dp
from kivy.uix.slider import Slider

from physics_sim.speeds import DEFAULT_SPEED, SPEEDS, format_speed
from physics_sim.ui.widgets import FlatButton, TextLabel, hbox, on_off_color, vbox


class SpeedControls:
    """Pause, and how fast the simulation plays."""

    def __init__(self):
        self.is_paused = False
        self.on_pause_toggle: Callable[[], None] | None = None
        self.on_speed_change: Callable[[float], None] | None = None
        self._setting_speed = False

        self.layout = vbox(spacing=6)
        self.pause_button = FlatButton(font_size=15, height=dp(42))
        self.pause_button.bind(on_release=self._toggle_pause)
        self.layout.add_widget(self.pause_button)

        self.speed_label = TextLabel(font_size=13, bold=True)
        self.layout.add_widget(self.speed_label)
        self.speed_slider = Slider(
            min=0,
            max=len(SPEEDS) - 1,
            step=1,
            size_hint_y=None,
            height=dp(28),
            cursor_size=(dp(22), dp(22)),
            padding=dp(12),
        )
        self.speed_slider.bind(value=self._on_speed_slider)
        self.layout.add_widget(self.speed_slider)

        ends = hbox(height=dp(16))
        for speed, halign in ((SPEEDS[0], "left"), (1.0, "center"), (SPEEDS[-1], "right")):
            ends.add_widget(TextLabel(format_speed(speed), font_size=11, halign=halign, min_height=0))
        self.layout.add_widget(ends)

        self.set_pause_enabled(False)
        self.set_speed(DEFAULT_SPEED)

    def _toggle_pause(self, *_):
        self.set_pause_enabled(not self.is_paused)
        if self.on_pause_toggle:
            self.on_pause_toggle()

    def _on_speed_slider(self, _slider, value):
        if self._setting_speed:
            return
        speed = SPEEDS[int(round(value))]
        self.speed_label.text = f"Speed: {format_speed(speed)}"
        if self.on_speed_change:
            self.on_speed_change(speed)

    def set_pause_enabled(self, enabled: bool) -> None:
        self.is_paused = enabled
        self.pause_button.text = "PAUSED" if enabled else "RUNNING"
        self.pause_button.set_color(on_off_color(not enabled))

    def set_speed(self, speed: float) -> None:
        """Show a speed, without calling ``on_speed_change``."""
        self._setting_speed = True
        try:
            self.speed_slider.value = SPEEDS.index(speed)
        finally:
            self._setting_speed = False
        self.speed_label.text = f"Speed: {format_speed(speed)}"

    def set_scene_locked(self, locked: bool) -> None:
        """The simulation stays paused while selecting a scene."""
        self.pause_button.disabled = locked

    def get_layout(self):
        return self.layout


__all__: list[str] = ["SpeedControls"]
