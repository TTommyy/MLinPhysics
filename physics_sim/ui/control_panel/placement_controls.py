from physics_sim.ui.utils import entity_type_name
from physics_sim.ui.widgets import FlatButton, hbox, on_off_color


class PlacementControls:
    """One button per type of entity. It starts adding that type, or stops."""

    def __init__(self):
        self.add_mode = False
        self.available_entity_types: list[type] = []
        self.selected_entity_type_index = 0
        self.type_buttons: dict[str, FlatButton] = {}

        self.on_add_mode_toggle = None
        self.on_object_type_change = None

        self.layout = hbox(spacing=4)

    def _press(self, index: int) -> None:
        if self.add_mode and index == self.selected_entity_type_index:
            self._switch(False)
        else:
            self._select(index)
            if not self.add_mode:
                self._switch(True)

    def _switch(self, enabled: bool) -> None:
        self.set_add_mode(enabled)
        if self.on_add_mode_toggle:
            self.on_add_mode_toggle(enabled)

    def _select(self, index: int) -> None:
        self.selected_entity_type_index = index
        self._refresh()
        if self.on_object_type_change:
            self.on_object_type_change(self.available_entity_types[index])

    def _refresh(self) -> None:
        for index, button in enumerate(self.type_buttons.values()):
            adding = self.add_mode and index == self.selected_entity_type_index
            button.set_color(on_off_color(adding))

    def set_add_mode(self, enabled: bool) -> None:
        """Set add mode programmatically (does not fire callbacks)."""
        self.add_mode = enabled
        self._refresh()

    def set_available_entity_types(self, entity_types: list[type]) -> None:
        self.available_entity_types = list(entity_types)
        self.selected_entity_type_index = 0
        self.layout.clear_widgets()
        self.type_buttons = {}
        for index, entity_class in enumerate(entity_types):
            name = entity_type_name(entity_class)
            # Sizes fit the length of the names, which differ a lot
            button = FlatButton(f"+ {name}", font_size=12, size_hint_x=len(name) + 4)
            button.bind(on_release=lambda _button, index=index: self._press(index))
            self.type_buttons[name] = button
            self.layout.add_widget(button)
        self._refresh()

    def get_selected_entity_type(self) -> type | None:
        if self.available_entity_types:
            return self.available_entity_types[self.selected_entity_type_index]
        return None

    def cycle_type(self) -> None:
        """Go to the next entity type, for the keyboard shortcut."""
        if self.available_entity_types:
            count = len(self.available_entity_types)
            self._select((self.selected_entity_type_index + 1) % count)

    def set_scene_locked(self, locked: bool) -> None:
        """Disable placement while selecting a scene."""
        for button in self.type_buttons.values():
            button.disabled = locked

    def get_layout(self):
        return self.layout


__all__: list[str] = ["PlacementControls"]
