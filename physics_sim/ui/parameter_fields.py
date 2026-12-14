"""Input fields for the parameters that forces and entities describe.

A description has a "type" (float, int, bool, vector or color), the current value as
"default", a "label", and optionally "min" and "max".
"""

import math
import re
from collections.abc import Callable
from typing import Any

from kivy.metrics import dp
from kivy.uix.checkbox import CheckBox

from physics_sim.core.color import sanitize_color
from physics_sim.ui.utils import format_number
from physics_sim.ui.widgets import ColorSwatch, InputField, TextLabel, hbox

MESSAGE_COLOR = (192, 57, 43)
_NORMAL_BACKGROUND = (1.0, 1.0, 1.0, 1.0)
_INVALID_BACKGROUND = (1.0, 0.72, 0.70, 1.0)
_HEIGHT = 26
_UNITS_OF_VECTOR = re.compile(r"\s*\[[^\]]*\]$")  # "Center [x, y]"


class ParameterField:
    """One parameter, with one box per number."""

    def __init__(
        self,
        name: str,
        meta: dict[str, Any],
        on_change: Callable[[str, Any], None],
        show_message: Callable[[str], None],
    ):
        self.name = name
        self.label = _UNITS_OF_VECTOR.sub("", meta.get("label", name))
        self.value = meta["default"]
        self.closed = False
        self._type = meta["type"]
        self._limits = (0, 255) if self._type == "color" else (meta.get("min"), meta.get("max"))
        self._on_change = on_change
        self._show_message = show_message

        self.widget = hbox(spacing=3, height=dp(_HEIGHT))
        self.checkbox: CheckBox | None = None
        self.inputs: list[InputField] = []
        self._shown: list[str] = []
        self._swatch: ColorSwatch | None = None
        if self._type == "bool":
            self.checkbox = CheckBox(
                active=bool(self.value), size_hint_x=None, width=dp(_HEIGHT), color=(0, 0, 0, 1)
            )
            self.checkbox.bind(active=self._on_checkbox)
            self.widget.add_widget(self.checkbox)
            return
        for number in self._numbers():
            box = InputField(self._text(number), font_size=12)
            box.height = dp(_HEIGHT)
            box.bind(line_height=self._center_text)  # Only known after the first layout
            self._center_text(box)
            box.bind(on_text_validate=lambda *_: self.commit(), focus=self._on_focus)
            self.inputs.append(box)
            self._shown.append(box.text)
            self.widget.add_widget(box)
        if self._type == "color":
            self._swatch = ColorSwatch(self.value, size=(dp(_HEIGHT), dp(_HEIGHT)))
            self.widget.add_widget(self._swatch)

    def _text(self, number: float) -> str:
        if self._type in ("int", "color"):
            return str(int(number))
        # Two decimals, as everywhere in the app, unless they would show a small number as zero
        return f"{number:g}" if 0.0 < abs(number) < 0.005 else format_number(float(number))

    def _numbers(self) -> list:
        if self._type == "color":
            return list(sanitize_color(self.value))
        return list(self.value) if self._type == "vector" else [self.value]

    def _with_number(self, index: int, number: float) -> Any:
        """The value with one number changed. The others stay exactly as they are."""
        if self._type == "int":
            return int(number)
        if self._type == "float":
            return number
        numbers = self._numbers()
        numbers[index] = number
        return sanitize_color(numbers) if self._type == "color" else numbers

    @staticmethod
    def _center_text(box: InputField, *_) -> None:
        box.padding = [dp(4), max(0, (box.height - box.line_height) / 2)]

    # ------------------------------------------------------------------ input
    def _on_focus(self, _box, focused: bool) -> None:
        if not focused:
            self.commit()

    def _on_checkbox(self, _checkbox, active: bool) -> None:
        if self.closed or active == bool(self.value):
            return
        if not self._apply(bool(active), ""):
            self.checkbox.active = bool(self.value)

    def commit(self) -> None:
        """Apply what was typed since the last time."""
        for index, box in enumerate(self.inputs):
            if not self.closed and box.text != self._shown[index]:
                self._read(index, box)

    def _read(self, index: int, box: InputField) -> None:
        try:
            typed = float(box.text)
        except ValueError:
            typed = math.nan
        if not math.isfinite(typed):
            box.background_color = _INVALID_BACKGROUND
            self._show_message(f"{self.label} needs a number. The old value is still used.")
            return
        low, high = self._limits
        number = typed if low is None else max(low, typed)
        number = number if high is None else min(high, number)
        message = ""
        if number != typed:
            message = self._limit_message(number)
        if self._apply(self._with_number(index, number), message):
            # Set before the text, which would otherwise count as typed
            self._shown[index] = self._text(self._numbers()[index])
            box.text = self._shown[index]
            box.background_color = _NORMAL_BACKGROUND
            if self._swatch is not None:
                self._swatch.set_color(self.value)
        else:
            box.background_color = _INVALID_BACKGROUND

    def _limit_message(self, number: float) -> str:
        low, high = self._limits
        if low is not None and high is not None:
            limits = f"between {low:g} and {high:g}"
        else:
            limits = f"at least {low:g}" if high is None else f"at most {high:g}"
        return f"{self.label} has to be {limits}, so it is {number:g} now."

    def _apply(self, value: Any, message: str) -> bool:
        previous = self.value
        self.value = value
        self._show_message(message)
        try:
            self._on_change(self.name, value)
        except ValueError as exc:
            self.value = previous
            self._show_message(str(exc))
            return False
        return True


class ParameterFields:
    """Fields for several parameters. Where they go is up to the panel.

    ``on_change`` gets the name and the new value when Enter is pressed or a field is left.
    It can raise ``ValueError`` to refuse it.
    """

    def __init__(
        self, parameters: dict[str, dict[str, Any]], on_change: Callable[[str, Any], None]
    ):
        self.message_label = TextLabel("", font_size=11, color=MESSAGE_COLOR, min_height=0)
        self.fields = {
            name: ParameterField(name, meta, on_change, self._show_message)
            for name, meta in parameters.items()
        }

    def _show_message(self, text: str) -> None:
        self.message_label.text = text

    def commit(self) -> None:
        """Apply what was typed.

        Call this before removing the fields. Kivy only takes the focus away after the click
        that removes them was handled.
        """
        for field in self.fields.values():
            field.commit()

    def close(self) -> None:
        """Ignore everything that still happens to these fields."""
        for field in self.fields.values():
            field.closed = True


__all__: list[str] = ["ParameterField", "ParameterFields"]
