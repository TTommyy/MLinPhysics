from physics_sim.ui.widgets import FlatButton, TextLabel, vbox


class SceneControls:
    """Entry points for saving and loading scenes."""

    def __init__(self):
        self.on_save_full = None
        self.on_save_partial = None
        self.on_load = None

        self.layout = vbox(spacing=6)
        self.layout.add_widget(TextLabel("Scene", font_size=13, bold=True))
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

    def set_locked(self, locked: bool) -> None:
        self.save_full_button.disabled = locked
        self.save_partial_button.disabled = locked
        self.load_button.disabled = locked

    def get_layout(self):
        return self.layout


__all__: list[str] = ["SceneControls"]
