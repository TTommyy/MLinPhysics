from kivy.uix.slider import Slider

from physics_sim.speeds import DEFAULT_SPEED, SPEEDS, format_speed
from physics_sim.ui.widgets import (
    BUTTON_ACTIVE_COLOR,
    BUTTON_COLOR,
    FlatButton,
    TextLabel,
    vbox,
)


def _state_color(enabled: bool):
    return BUTTON_ACTIVE_COLOR if enabled else BUTTON_COLOR


class DisplayControls:
    """Widget group for display and simulation controls."""

    def __init__(self, button_width: int | None = None):
        self.is_paused = False
        self.dimensions: int = 2
        self.button_width = button_width

        self.on_grid_toggle = None
        self.on_pause_toggle = None
        self.on_forces_toggle = None
        self.on_entities_toggle = None
        self.on_dimension_toggle = None
        self.on_edit_entity = None
        self.on_speed_change = None
        self._setting_speed = False

        self.layout = vbox(spacing=6)
        self._build()

    def _build(self):
        """Build widget layout."""
        self.layout.add_widget(TextLabel("Display Options", font_size=13, bold=True))

        self.dimension_button = FlatButton(
            "2D/3D: 2D", color=_state_color(False)
        )
        self.dimension_button.bind(on_release=self._toggle_dimension)
        self.layout.add_widget(self.dimension_button)

        self.grid_button = FlatButton("Grid: ON", color=_state_color(True))
        self.grid_button.bind(on_release=self._toggle_grid)
        self.layout.add_widget(self.grid_button)

        self.forces_button = FlatButton("Forces: OFF", color=_state_color(False))
        self.forces_button.bind(on_release=self._toggle_forces)
        self.layout.add_widget(self.forces_button)

        self.entities_button = FlatButton("Entities: ON", color=_state_color(True))
        self.entities_button.bind(on_release=self._toggle_entities)
        self.layout.add_widget(self.entities_button)

        self.pause_button = FlatButton("Pause: OFF", color=_state_color(False))
        self.pause_button.bind(on_release=self._toggle_pause)
        self.layout.add_widget(self.pause_button)

        self.speed_label = TextLabel(f"Speed: {format_speed(DEFAULT_SPEED)}", font_size=12)
        self.layout.add_widget(self.speed_label)
        self.speed_slider = Slider(
            min=0,
            max=len(SPEEDS) - 1,
            step=1,
            value=SPEEDS.index(DEFAULT_SPEED),
            size_hint_y=None,
            height=28,
        )
        self.speed_slider.bind(value=self._on_speed_slider)
        self.layout.add_widget(self.speed_slider)

    def _toggle_dimension(self, *_):
        """Toggle between 2D and 3D simulation modes."""
        new_dim = 3 if self.dimensions == 2 else 2
        self.set_dimensions(new_dim)
        if self.on_dimension_toggle:
            try:
                self.on_dimension_toggle(new_dim)
            except TypeError:
                self.on_dimension_toggle()

    def _toggle_grid(self, *_):
        """Toggle grid display."""
        if self.on_grid_toggle:
            self.on_grid_toggle()

    def _toggle_pause(self, *_):
        """Toggle pause state."""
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

    def _toggle_forces(self, *_):
        """Toggle forces overlay display."""
        if self.on_forces_toggle:
            self.on_forces_toggle()

    def _toggle_entities(self, *_):
        """Toggle drawing of entities."""
        if self.on_entities_toggle:
            self.on_entities_toggle()

    def set_dimensions(self, dimensions: int):
        """Set 2D/3D toggle button state programmatically."""
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        self.dimensions = int(dimensions)
        is_3d = self.dimensions == 3
        self.dimension_button.text = f"2D/3D: {'3D' if is_3d else '2D'}"
        self.dimension_button.set_color(_state_color(is_3d))

    def set_grid_enabled(self, enabled: bool):
        """Set grid display state."""
        self.grid_button.text = f"Grid: {'ON' if enabled else 'OFF'}"
        self.grid_button.set_color(_state_color(enabled))

    def set_pause_enabled(self, enabled: bool):
        """Set pause state programmatically."""
        self.is_paused = enabled
        self.pause_button.text = f"Pause: {'ON' if enabled else 'OFF'}"
        self.pause_button.set_color(_state_color(enabled))

    def set_forces_enabled(self, enabled: bool):
        """Set forces overlay state."""
        self.forces_button.text = f"Forces: {'ON' if enabled else 'OFF'}"
        self.forces_button.set_color(_state_color(enabled))

    def set_entities_enabled(self, enabled: bool):
        """Set entities display state."""
        self.entities_button.text = f"Entities: {'ON' if enabled else 'OFF'}"
        self.entities_button.set_color(_state_color(enabled))

    def set_speed(self, speed: float):
        """Show a speed, without calling ``on_speed_change``."""
        self._setting_speed = True
        try:
            self.speed_slider.value = SPEEDS.index(speed)
        finally:
            self._setting_speed = False
        self.speed_label.text = f"Speed: {format_speed(speed)}"

    def set_scene_locked(self, locked: bool):
        """Disable the controls that can't be used while selecting a scene."""
        self.dimension_button.disabled = locked
        self.pause_button.disabled = locked

    def get_layout(self):
        """Get the widget layout."""
        return self.layout


__all__: list[str] = ["DisplayControls"]
