import re
from collections.abc import Callable
from typing import Any

from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.stacklayout import StackLayout

from physics_sim.core import Force, LayoutRegion
from physics_sim.ui.parameter_fields import ParameterField, ParameterFields
from physics_sim.ui.sections.base_section import BaseSection
from physics_sim.ui.utils import color_to_rgba
from physics_sim.ui.widgets import (
    BUTTON_ACTIVE_COLOR,
    BUTTON_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    FlatButton,
    Panel,
    TextLabel,
    VerticalScroll,
    hbox,
    vbox,
)

PANEL_BG = (135, 206, 250)  # light sky blue
EDITOR_BG = (225, 240, 252)
NAME_COLOR = (168, 218, 249)
INACTIVE_COLOR = (127, 140, 141)
SELECTED_ROW_COLOR = (255, 246, 191)
_ROW_HEIGHT = 31
_NUMBER_WIDTH = 74


def _display_name(force_class: type[Force]) -> str:
    """For example ``Spring Tether`` for SpringTetherPBD."""
    name = re.sub(r"(Constraint)?PBD$|Force$", "", force_class.get_name())
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


class ForceManagerSection(BaseSection):
    """Switches forces on and off, and changes their parameters at once."""

    def __init__(
        self,
        region: LayoutRegion | None = None,
        forces: list[type[Force]] | None = None,
        dimensions: int = 2,
        **kwargs,
    ):
        super().__init__(region, background_color=PANEL_BG, **kwargs)
        self.orientation = "horizontal"

        self.dimensions: int = int(dimensions)
        self._force_types: list[type[Force]] = list(forces or [])
        self._active_forces: dict[str, Force] = {}
        self._active_force_list: list[Force] = []
        self._selection = None
        self._on_selection_change = None

        self.chosen: type[Force] | None = self._force_types[0] if self._force_types else None
        self.edited_force: Force | None = None
        self.fields: ParameterFields | None = None
        self.switches: dict[str, FlatButton] = {}
        self.name_buttons: dict[str, FlatButton] = {}
        self.selection_rows: dict[str, FlatButton] = {}

        self.on_force_toggle: Callable[[type[Force], bool], None] | None = None
        # Raises ValueError if the value isn't possible
        self.on_parameter_change: Callable[[Force, str, Any], None] | None = None
        # Gives the values that a force has while it is off
        self.get_inactive_force: Callable[[type[Force]], Force] = lambda force_class: force_class()

        self._build_skeleton()
        self._build()

    # ------------------------------------------------------------------ building
    def _build_skeleton(self) -> None:
        left = BoxLayout(
            orientation="vertical", size_hint_x=0.38, spacing=dp(4), padding=[dp(8), dp(6)]
        )
        title = hbox(spacing=10, height=dp(22))
        self.title_label = TextLabel(
            "FORCE MANAGER", font_size=16, bold=True, size_hint_x=0.42, pos_hint={"center_y": 0.5}
        )
        # Also names active forces that are scrolled out of view
        self.active_label = TextLabel(
            font_size=12, size_hint_x=0.58, pos_hint={"center_y": 0.5}, shorten=True,
            shorten_from="right", max_lines=1,
        )  # fmt: skip
        title.add_widget(self.title_label)
        title.add_widget(self.active_label)
        left.add_widget(title)
        self.list_scroll = VerticalScroll(padding=[0, 0, dp(12), 0])  # room for the bar
        left.add_widget(self.list_scroll)
        self._list = GridLayout(cols=2, spacing=[dp(8), dp(5)], size_hint_y=None)
        self._list.bind(minimum_height=self._list.setter("height"))
        self.list_scroll.content.add_widget(self._list)

        editor_panel = Panel(
            background_color=EDITOR_BG, border_color=None, orientation="vertical", size_hint_x=0.62
        )
        self.editor_scroll = VerticalScroll(spacing=6, padding=[dp(14), dp(8)])
        editor_panel.add_widget(self.editor_scroll)

        self.add_widget(left)
        self.add_widget(editor_panel)

    def _build(self) -> None:
        self._build_list()
        self._build_editor()

    def _build_list(self) -> None:
        self._list.clear_widgets()
        self.switches.clear()
        self.name_buttons.clear()
        self.selection_rows.clear()
        for force_class in self._force_types:
            if self._selection is not None:
                self._list.add_widget(self._selection_row(force_class))
            else:
                self._list.add_widget(self._force_row(force_class))
        self._refresh_list()

    def _force_row(self, force_class: type[Force]) -> BoxLayout:
        name = force_class.get_name()
        row = hbox(spacing=0, height=dp(_ROW_HEIGHT))
        switch = FlatButton(size_hint_x=None, width=dp(44), height=dp(_ROW_HEIGHT))
        switch.bind(on_release=lambda *_: self._toggle(force_class))
        choose = FlatButton(_display_name(force_class), height=dp(_ROW_HEIGHT))
        choose.color = color_to_rgba(TEXT_COLOR)
        choose.bind(on_release=lambda *_: self.choose(force_class))
        row.add_widget(switch)
        row.add_widget(choose)
        self.switches[name] = switch
        self.name_buttons[name] = choose
        return row

    def _refresh_list(self) -> None:
        names = [_display_name(f) for f in self._force_types if f.get_name() in self._active_forces]
        count = f" ({len(names)})" if len(names) > 2 else ""
        self.active_label.text = f"On{count}: {', '.join(names)}" if names else "All off"
        for name, switch in self.switches.items():
            is_active = name in self._active_forces
            switch.text = "ON" if is_active else "OFF"
            switch.set_color(BUTTON_ACTIVE_COLOR if is_active else INACTIVE_COLOR)
            chosen = name == self.chosen.get_name()
            self.name_buttons[name].bold = chosen
            self.name_buttons[name].set_color(EDITOR_BG if chosen else NAME_COLOR)

    def _selection_row(self, force_class: type[Force]) -> FlatButton:
        name = force_class.get_name()
        picked = self._selection.is_force_type_selected(name)
        row = FlatButton(
            f"{'[x]' if picked else '[  ]'}  {_display_name(force_class)}",
            color=SELECTED_ROW_COLOR if picked else BUTTON_COLOR,
            height=dp(_ROW_HEIGHT),
        )
        if picked:
            row.color = (0.1, 0.1, 0.1, 1)
        row.disabled = name not in self._active_forces
        row.bind(on_release=lambda *_: self._on_row_release(name))
        self.selection_rows[name] = row
        return row

    def _build_selection_summary(self) -> None:
        picked = sorted({_display_name(type(f)) for f in self._selection.forces})
        for text in (
            ", ".join(picked) if picked else "None yet. Click an active force on the left.",
            "Forces that are OFF can't be saved.",
        ):
            self.editor_scroll.content.add_widget(
                TextLabel(text, font_size=12, color=MUTED_TEXT_COLOR)
            )

    def _close_fields(self) -> None:
        if self.fields is not None:
            fields, self.fields = self.fields, None
            fields.commit()
            fields.close()

    def _build_editor(self) -> None:
        self._close_fields()
        self.edited_force = None
        content = self.editor_scroll.content
        content.clear_widgets()
        if self._selection is not None:
            content.add_widget(TextLabel("Forces to save", font_size=15, bold=True))
            self._build_selection_summary()
            return
        if self.chosen is None:
            return
        self.edited_force = self._force_of(self.chosen)
        title = f"[b][size=15]{_display_name(self.chosen)}[/size][/b]"
        content.add_widget(
            TextLabel(f"{title}    {self.chosen.get_description()}", font_size=12, markup=True)
        )
        self.fields = ParameterFields(
            self.edited_force.get_settable_parameters(), self._on_change
        )
        rows = StackLayout(size_hint_y=None, spacing=[dp(18), dp(6)])
        rows.bind(minimum_height=rows.setter("height"))
        for field in self.fields.fields.values():
            rows.add_widget(self._field_cell(field))
        content.add_widget(rows)
        content.add_widget(self.fields.message_label)

    @staticmethod
    def _field_cell(field: ParameterField) -> BoxLayout:
        numbers = len(field.inputs)
        field.widget.size_hint_x = None
        field.widget.width = dp(_NUMBER_WIDTH) * max(1, numbers) + field.widget.spacing * numbers
        cell = vbox(spacing=1, size_hint_x=None, width=max(dp(132), field.widget.width))
        cell.add_widget(TextLabel(field.label, font_size=12))
        cell.add_widget(field.widget)
        return cell

    def _force_of(self, force_class: type[Force]) -> Force:
        active = self._active_forces.get(force_class.get_name())
        return active if active is not None else self.get_inactive_force(force_class)

    # ------------------------------------------------------------------ input
    def choose(self, force_class: type[Force]) -> None:
        """Show the parameters of a force."""
        self._close_fields()
        self.chosen = force_class
        self._refresh_list()
        self._build_editor()

    def _toggle(self, force_class: type[Force]) -> None:
        self.choose(force_class)
        if self.on_force_toggle:
            self.on_force_toggle(force_class, force_class.get_name() not in self._active_forces)

    def _on_change(self, name: str, value: Any) -> None:
        if self.on_parameter_change:
            self.on_parameter_change(self.edited_force, name, value)

    def _on_row_release(self, force_name: str) -> None:
        self._selection.toggle_force_type(force_name, self._active_force_list)
        self._build()
        if self._on_selection_change:
            self._on_selection_change()

    # ------------------------------------------------------------------ public API
    def set_selection_mode(self, selection, on_change=None) -> None:
        """Make rows selectable, or return to normal with ``selection=None``."""
        self._close_fields()
        self._selection = selection
        self._on_selection_change = on_change
        self.title_label.text = "FORCE MANAGER" if selection is None else "FORCE INVENTORY"
        self._build()

    def refresh_selection(self) -> None:
        if self._selection is not None:
            self._build()

    def set_dimensions(self, dimensions: int) -> None:
        """Start again for other dimensions. The forces that were active are gone."""
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        self._close_fields()
        self.dimensions = int(dimensions)
        self._active_forces = {}
        self._active_force_list = []
        self._build()

    def update_active_forces(self, active_forces: list[Force]) -> None:
        """Show which forces are on. Keeps the fields if their force is still the same."""
        self._active_forces = {type(f).get_name(): f for f in active_forces}
        self._active_force_list = list(active_forces)
        if self._selection is not None:
            self._build()
            return
        self._refresh_list()
        if self.chosen is not None and self._force_of(self.chosen) is not self.edited_force:
            self._build_editor()

    def on_draw(self):
        pass


__all__: list[str] = ["ForceManagerSection"]
