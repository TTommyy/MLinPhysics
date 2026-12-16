from physics_sim.ui.widgets import MUTED_TEXT_COLOR, FlatButton, TextLabel, vbox


class SceneControls:
    """2D or 3D, and saving and loading scenes."""

    def __init__(self):
        self.dimensions = 2
        self.on_dimension_toggle = None
        self.on_save_full = None
        self.on_save_partial = None
        self.on_load = None

        self.layout = vbox(spacing=6)
        self.layout.add_widget(TextLabel("Dimensions", font_size=13, bold=True))
        self.dimension_button = FlatButton()
        self.dimension_button.bind(on_release=self._toggle_dimension)
        self.layout.add_widget(self.dimension_button)
        self.layout.add_widget(
            TextLabel("Switching empties the scene.", font_size=11, color=MUTED_TEXT_COLOR)
        )
        self.set_dimensions(2)

        self.layout.add_widget(TextLabel("Files", font_size=13, bold=True))
        self.save_full_button = self._add_button("Save Full Scene", "on_save_full")
        self.save_partial_button = self._add_button(
            "Save Partial Scene...", "on_save_partial"
        )
        self.load_button = self._add_button("Load Scene...", "on_load")

    def _add_button(self, text: str, callback_name: str) -> FlatButton:
        button = FlatButton(text)

        def release(*_):
            callback = getattr(self, callback_name)
            if callback:
                callback()

        button.bind(on_release=release)
        self.layout.add_widget(button)
        return button

    def _toggle_dimension(self, *_):
        self.set_dimensions(3 if self.dimensions == 2 else 2)
        if self.on_dimension_toggle:
            self.on_dimension_toggle(self.dimensions)

    def set_dimensions(self, dimensions: int) -> None:
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        self.dimensions = int(dimensions)
        self.dimension_button.text = f"2D/3D: {self.dimensions}D"

    def set_locked(self, locked: bool) -> None:
        self.dimension_button.disabled = locked
        self.save_full_button.disabled = locked
        self.save_partial_button.disabled = locked
        self.load_button.disabled = locked

    def get_layout(self):
        return self.layout


__all__: list[str] = ["SceneControls"]
