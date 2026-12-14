from collections.abc import Callable

from physics_sim.scene.trail_choice import TRAILS_OFF
from physics_sim.ui.widgets import FlatButton, TextLabel, hbox, on_off_color, vbox

_TEXTURE_LABELS = {
    "ball": "Ball",
    "rotating_ball": "Rotating ball",
    "circle": "Circle",
    "rectangle": "Rectangle",
}


class StyleControls:
    """What is shown, and how it looks."""

    def __init__(self):
        self.on_grid_toggle: Callable[[], None] | None = None
        self.on_forces_toggle: Callable[[], None] | None = None
        self.on_entities_toggle: Callable[[], None] | None = None
        self.on_trails_toggle: Callable[[], None] | None = None
        self.on_clear_trails: Callable[[], None] | None = None
        # Called with "grid", "forces" or "trails", and with a field of EntityTextures
        self.on_style_change: Callable[[str], None] | None = None
        self.on_texture_change: Callable[[str], None] | None = None

        self.layout = vbox(spacing=5)
        self.grid_button = self._button("on_grid_toggle")
        self.forces_button = self._button("on_forces_toggle")
        self.trails_button = self._button("on_trails_toggle")
        self.entities_button = self._button("on_entities_toggle")
        self.clear_trails_button = self._button("on_clear_trails", text="Clear Trails")
        self.style_buttons = {
            part: self._button("on_style_change", part) for part in ("grid", "forces", "trails")
        }
        self.texture_buttons = {
            kind: self._button("on_texture_change", kind) for kind in _TEXTURE_LABELS
        }

        self._add_row(self.grid_button, self.style_buttons["grid"])
        self._add_row(self.forces_button, self.style_buttons["forces"])
        self._add_row(self.trails_button, self.style_buttons["trails"])
        self._add_row(self.entities_button, self.clear_trails_button)
        self.layout.add_widget(TextLabel("Textures", font_size=13, bold=True))
        for kind, label in _TEXTURE_LABELS.items():
            name = TextLabel(label, font_size=12, pos_hint={"center_y": 0.5})
            self._add_row(name, self.texture_buttons[kind])

        self.set_grid_enabled(True)
        self.set_forces_enabled(False)
        self.set_entities_enabled(True)
        self.set_trail_mode(TRAILS_OFF)

    def _button(self, callback_name: str, *args: str, text: str = "") -> FlatButton:
        button = FlatButton(text)

        def release(*_):
            callback = getattr(self, callback_name)
            if callback:
                callback(*args)

        button.bind(on_release=release)
        return button

    def _add_row(self, left, right) -> None:
        row = hbox(spacing=5, height=right.height)
        row.add_widget(left)
        row.add_widget(right)
        self.layout.add_widget(row)

    # ------------------------------------------------------------------ showing the state
    @staticmethod
    def _show(button: FlatButton, name: str, enabled: bool) -> None:
        button.text = f"{name}: {'ON' if enabled else 'OFF'}"
        button.set_color(on_off_color(enabled))

    def set_grid_enabled(self, enabled: bool) -> None:
        self._show(self.grid_button, "Grid", enabled)

    def set_forces_enabled(self, enabled: bool) -> None:
        self._show(self.forces_button, "Forces", enabled)

    def set_entities_enabled(self, enabled: bool) -> None:
        self._show(self.entities_button, "Entities", enabled)

    def set_trail_mode(self, mode: str) -> None:
        """Show which trails are drawn, one of ``TRAIL_MODES``."""
        self.trails_button.text = f"Trails: {mode.upper()}"
        self.trails_button.set_color(on_off_color(mode != TRAILS_OFF))

    def set_style(self, part: str, name: str) -> None:
        self.style_buttons[part].text = f"{name} \u203a"

    def set_texture(self, kind: str, style: str) -> None:
        self.texture_buttons[kind].text = f"{style} \u203a"

    def get_layout(self):
        return self.layout


__all__: list[str] = ["StyleControls"]
