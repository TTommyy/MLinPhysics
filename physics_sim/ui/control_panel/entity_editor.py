from collections.abc import Callable
from typing import Any

import numpy as np

from physics_sim.core import Entity
from physics_sim.scene.trail_choice import TrailChoice
from physics_sim.ui.parameter_fields import ParameterFields
from physics_sim.ui.utils import entity_type_name
from physics_sim.ui.widgets import (
    BUTTON_DANGER_COLOR,
    MUTED_TEXT_COLOR,
    FlatButton,
    TextLabel,
    TrailButton,
    hbox,
    on_off_color,
    vbox,
)

BODY, MOTION, LOOK = GROUPS = ("Body", "Motion", "Look")
_MOTION = ("position", "velocity", "enable_rotation", "angular_velocity", "orientation")
_LOOK = ("color",)
_NEEDS_ROTATION = ("angular_velocity", "orientation")
_LABEL_WIDTH = 0.36
# Where the usual label is too long for this panel
_SHORT_LABELS = {
    "friction_coefficient": "Friction",
    "drag_coefficient": "Drag",
    "velocity": "Velocity",
    "enable_rotation": "Rotates",
    "angular_velocity": "Spin (rad/s)",
    "orientation": "Angle (rad)",
}
CLOSE_COLOR = (127, 140, 141)


class EntityEditorPanel:
    """Sets up a new entity, or edits one. Changes apply at once."""

    def __init__(self, dimensions: int = 2):
        self.dimensions: int = int(dimensions)
        self.mode = "idle"  # idle, add, edit
        self.entity_class: type | None = None
        self.entity_instance: Entity | None = None
        self.group = BODY
        self.fields: ParameterFields | None = None
        self.group_buttons: dict[str, FlatButton] = {}
        self.close_button: FlatButton | None = None
        self.delete_button: FlatButton | None = None
        # The parameters of what is shown. "default" is always the current value.
        self._parameters: dict[str, dict[str, Any]] = {}
        self._new_parameters: dict[type, dict[str, dict[str, Any]]] = {}
        self._trail_choice: TrailChoice | None = None
        self._on_trail_toggle: Callable[[str], None] | None = None
        self._trail_button: TrailButton | None = None

        # Gets the id of the entity, the name of the parameter and its new value. Raises
        # ValueError if the value isn't possible.
        self.on_change: Callable[[str, str, Any], None] | None = None
        self.on_delete: Callable[[str], None] | None = None
        self.on_close: Callable[[], None] | None = None

        self.layout = vbox(spacing=5)
        self._build()

    # ------------------------------------------------------------------ building
    def _close_fields(self) -> None:
        if self.fields is not None:
            fields, self.fields = self.fields, None
            fields.commit()
            fields.close()

    def _build(self) -> None:
        self.layout.clear_widgets()
        self.group_buttons = {}
        self.close_button = None
        self.delete_button = None
        self._trail_button = None
        if self.mode == "idle":
            self._add_text("Choose above what to add, or click an entity to edit it.")
            return
        if self.mode == "add":
            self._add_title(f"New {entity_type_name(self.entity_class)} ({self.dimensions}D)")
            self._add_text("Click in the viewport to place it.")
        else:
            entity = self.entity_instance
            self._add_title(f"{entity_type_name(type(entity))} [{entity.id}]")
        self._build_groups()
        self._build_fields()
        self._build_buttons()

    def _add_title(self, text: str) -> None:
        self.layout.add_widget(TextLabel(text, font_size=14, bold=True))

    def _add_text(self, text: str) -> None:
        self.layout.add_widget(TextLabel(text, font_size=12, color=MUTED_TEXT_COLOR))

    def _group_of(self, name: str) -> str:
        if name in _LOOK:
            return LOOK
        # Obstacles don't move, so their position says what they are like
        return MOTION if name in _MOTION and "velocity" in self._parameters else BODY

    def _build_groups(self) -> None:
        shown = self._shown_group()
        row = hbox(spacing=4)
        for group in self._used_groups():
            button = FlatButton(group, color=on_off_color(group == shown))
            button.bind(on_release=lambda _button, group=group: self._show_group(group))
            self.group_buttons[group] = button
            row.add_widget(button)
        self.layout.add_widget(row)

    def _shown_group(self) -> str:
        """The chosen group, or the first one if this entity doesn't have it."""
        groups = self._used_groups()
        return self.group if self.group in groups or not groups else groups[0]

    def _used_groups(self) -> list[str]:
        used = {self._group_of(name) for name in self._parameters}
        return [group for group in GROUPS if group in used]

    def _show_group(self, group: str) -> None:
        self._close_fields()
        self.group = group
        self._build()

    def _is_visible(self, name: str) -> bool:
        rotation = self._parameters.get("enable_rotation")
        if name in _NEEDS_ROTATION and rotation is not None and not rotation["default"]:
            return False
        return self._group_of(name) == self._shown_group()

    def _build_fields(self) -> None:
        self.fields = ParameterFields(
            {name: meta for name, meta in self._parameters.items() if self._is_visible(name)},
            self._change,
        )
        for name, field in self.fields.fields.items():
            self._add_row(_SHORT_LABELS.get(name, field.label), field.widget)
        is_ball = "enable_rotation" in self._parameters
        if self.mode == "edit" and is_ball and self._trail_choice and self._shown_group() == LOOK:
            self._trail_button = TrailButton(
                self._trail_choice, self.entity_instance.id, self._on_trail_toggle
            )
            self.layout.add_widget(self._trail_button)
        self.layout.add_widget(self.fields.message_label)

    def _add_row(self, label: str, widget) -> None:
        row = hbox(spacing=4, height=widget.height)
        row.add_widget(
            TextLabel(label, font_size=12, size_hint_x=_LABEL_WIDTH, pos_hint={"center_y": 0.5})
        )
        widget.size_hint_x = 1 - _LABEL_WIDTH
        row.add_widget(widget)
        self.layout.add_widget(row)

    def _build_buttons(self) -> None:
        row = hbox(spacing=6)
        adding = self.mode == "add"
        self.close_button = FlatButton("Done adding" if adding else "Close", color=CLOSE_COLOR)
        self.close_button.bind(on_release=lambda *_: self.on_close and self.on_close())
        row.add_widget(self.close_button)
        if not adding:
            self.delete_button = FlatButton("Delete", color=BUTTON_DANGER_COLOR)
            self.delete_button.bind(on_release=self._delete)
            row.add_widget(self.delete_button)
        self.layout.add_widget(row)

    # ------------------------------------------------------------------ input
    def _change(self, name: str, value: Any) -> None:
        if self.mode == "edit" and self.on_change:
            self.on_change(self.entity_instance.id, name, value)
        self._parameters[name]["default"] = value
        if name == "enable_rotation" and self.fields is not None:
            # Shows or hides what only matters with rotation
            self._close_fields()
            self._build()

    def _delete(self, *_) -> None:
        self.fields.close()  # What was typed doesn't matter any more
        if self.on_delete:
            self.on_delete(self.entity_instance.id)

    # ------------------------------------------------------------------ public API
    def set_dimensions(self, dimensions: int) -> None:
        """Update active spatial dimensionality (2 or 3)."""
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        self._close_fields()
        self.dimensions = int(dimensions)
        self._new_parameters.clear()
        if self.mode == "add":
            self.set_entity_type(self.entity_class)
        else:
            self.clear()

    def set_trail_choice(self, choice: TrailChoice, on_toggle: Callable[[str], None]) -> None:
        """Offer a Trail button when editing a ball."""
        self._trail_choice = choice
        self._on_trail_toggle = on_toggle

    def refresh_trail_button(self) -> None:
        if self._trail_button is not None:
            self._trail_button.refresh()

    def set_entity_type(self, entity_class: type) -> None:
        """Set up a new entity of this type, with the values used last."""
        self._close_fields()
        self.mode = "add"
        self.entity_class = entity_class
        self.entity_instance = None
        if entity_class not in self._new_parameters:
            self._new_parameters[entity_class] = _copy(
                entity_class.get_default_parameters(dimensions=self.dimensions)
            )
        self._parameters = self._new_parameters[entity_class]
        self._build()

    def set_entity_instance(self, entity: Entity) -> None:
        self._close_fields()
        self.mode = "edit"
        self.entity_class = None
        self.entity_instance = entity
        self._parameters = _copy(entity.get_settable_parameters())
        self._build()

    def clear(self) -> None:
        """Reset to idle state."""
        self._close_fields()
        self.mode = "idle"
        self.entity_class = None
        self.entity_instance = None
        self._parameters = {}
        self._build()

    def get_parameters(self) -> dict[str, Any]:
        """All values as they are now, also of groups that aren't shown."""
        if self.fields is not None:
            self.fields.commit()
        return {name: meta["default"] for name, meta in self._parameters.items()}

    def get_entity_object(
        self, position: np.ndarray, entity_id: str | None = None
    ) -> Entity | None:
        """A new entity with these values, or ``None`` if none is being set up."""
        if self.mode != "add":
            return None
        parameters = self.get_parameters()
        for name, value in parameters.items():
            if self._parameters[name]["type"] == "vector":
                parameters[name] = np.asarray(value, dtype=np.float64)
        if entity_id is not None:
            parameters["entity_id"] = entity_id
        return self.entity_class(position=np.asarray(position, dtype=np.float64), **parameters)

    def get_layout(self):
        return self.layout


def _copy(parameters: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {name: dict(meta) for name, meta in parameters.items() if meta.get("default") is not None}


__all__: list[str] = ["EntityEditorPanel"]
