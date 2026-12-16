from kivy.metrics import dp
from kivy.uix.gridlayout import GridLayout

from physics_sim.ui.utils import entity_type_name
from physics_sim.ui.widgets import FlatButton, VerticalScroll, on_off_color

_COLUMNS = 3
_VISIBLE_ROWS = 2  # More rows can be scrolled
_ROW_HEIGHT = 30
_SPACING = 4


class PlacementControls:
    """One button per type of entity. It starts adding that type, or stops."""

    def __init__(self):
        self.add_mode = False
        self.available_entity_types: list[type] = []
        self.selected_entity_type_index = 0
        self.type_buttons: dict[str, FlatButton] = {}

        self.on_add_mode_toggle = None
        self.on_object_type_change = None

        self.layout = VerticalScroll(size_hint_y=None)
        self._grid = GridLayout(cols=_COLUMNS, spacing=dp(_SPACING), size_hint_y=None)
        self._grid.bind(minimum_height=self._grid.setter("height"))
        self.layout.content.add_widget(self._grid)
        self._fit()

    def _fit(self) -> None:
        rows = -(-len(self.type_buttons) // _COLUMNS)
        visible = max(1, min(rows, _VISIBLE_ROWS))
        # Half of the next row shows that there is more
        more = _ROW_HEIGHT / 2 if rows > visible else 0
        self.layout.height = dp(visible * (_ROW_HEIGHT + _SPACING) - _SPACING + more)
        self.layout.content.padding = [0, 0, dp(12) if more else 0, 0]  # room for the bar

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
        self._scroll_to_selected()
        if self.on_object_type_change:
            self.on_object_type_change(self.available_entity_types[index])

    def _scroll_to_selected(self) -> None:
        if self._grid.height > self.layout.height:
            button = list(self.type_buttons.values())[self.selected_entity_type_index]
            self.layout.scroll_to(button, padding=0, animate=False)

    def _refresh(self) -> None:
        for index, button in enumerate(self.type_buttons.values()):
            adding = self.add_mode and index == self.selected_entity_type_index
            button.set_color(on_off_color(adding))

    def set_add_mode(self, enabled: bool) -> None:
        """Set add mode programmatically (does not fire callbacks)."""
        self.add_mode = enabled
        self._refresh()
        if enabled:
            self._scroll_to_selected()

    def set_available_entity_types(self, entity_types: list[type]) -> None:
        self.available_entity_types = list(entity_types)
        self.selected_entity_type_index = 0
        self._grid.clear_widgets()
        self.type_buttons = {}
        for index, entity_class in enumerate(entity_types):
            name = entity_type_name(entity_class)
            button = FlatButton(f"+ {name}", font_size=12, height=dp(_ROW_HEIGHT))
            button.bind(on_release=lambda _button, index=index: self._press(index))
            self.type_buttons[name] = button
            self._grid.add_widget(button)
        self._fit()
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
