from physics_sim.scene.model import format_counts
from physics_sim.ui.widgets import (
    BUTTON_ACTIVE_COLOR,
    MUTED_TEXT_COLOR,
    FlatButton,
    TextLabel,
    hbox,
    vbox,
)

SECONDARY_COLOR = (127, 140, 141)


class SceneSelectionPanel:
    """Controls shown in place of the Entity Editor while selecting a scene."""

    def __init__(self):
        self.on_select_all = None
        self.on_clear = None
        self.on_save = None
        self.on_cancel = None

        self.layout = vbox(spacing=6)
        self.count_label = TextLabel("", font_size=13, bold=True)
        self.layout.add_widget(self.count_label)
        self.layout.add_widget(
            TextLabel(
                "Click an entity or record to toggle it. "
                "Drag in the viewport to circle entities.",
                font_size=12,
                color=MUTED_TEXT_COLOR,
            )
        )

        row = hbox(spacing=6)
        self.select_all_button = self._button("Select All", "on_select_all", SECONDARY_COLOR)
        self.clear_button = self._button("Clear", "on_clear", SECONDARY_COLOR)
        row.add_widget(self.select_all_button)
        row.add_widget(self.clear_button)
        self.layout.add_widget(row)

        self.save_button = self._button("Save Selection...", "on_save", BUTTON_ACTIVE_COLOR)
        self.cancel_button = self._button("Cancel", "on_cancel", SECONDARY_COLOR)
        self.layout.add_widget(self.save_button)
        self.layout.add_widget(self.cancel_button)
        self.update_counts(0, 0, False)

    def _button(self, text: str, callback_name: str, color) -> FlatButton:
        button = FlatButton(text, color=color)

        def release(*_):
            callback = getattr(self, callback_name)
            if callback:
                callback()

        button.bind(on_release=release)
        return button

    def update_counts(self, entities: int, forces: int, all_selected: bool) -> None:
        self.count_label.text = f"Selected: {format_counts(entities, forces)}"
        self.save_button.disabled = entities == 0 and forces == 0
        self.select_all_button.disabled = all_selected

    def get_layout(self):
        return self.layout


__all__: list[str] = ["SceneSelectionPanel"]
