from physics_sim.speeds import DEFAULT_SPEED, format_speed
from physics_sim.ui.widgets import TextLabel, vbox


def _count(type_name: str, count: int) -> str:
    """For example ``1 circle`` for a CIRCLE_OBSTACLE."""
    noun = type_name.removesuffix("_OBSTACLE").replace("_", " ").lower()
    return f"{count} {noun}{'' if count == 1 else 's'}"


class StatusDisplay:
    """FPS, speed, entities and mode in two lines."""

    def __init__(self):
        self._fps = 0.0
        self._speed = format_speed(DEFAULT_SPEED)
        self._paused = False
        self._counts: dict[str, int] = {}

        self.layout = vbox(spacing=1)
        self.summary_label = TextLabel(font_size=12)
        self.mode_label = TextLabel("Mode: Running", font_size=12)
        self.layout.add_widget(self.summary_label)
        self.layout.add_widget(self.mode_label)
        self._refresh()

    def _refresh(self) -> None:
        counts = ", ".join(_count(*item) for item in self._counts.items()) or "no entities"
        speed = "paused" if self._paused else self._speed
        text = f"{self._fps:.0f} FPS \u00b7 {speed} \u00b7 {counts}"
        if self.summary_label.text != text:
            self.summary_label.text = text

    def update_debug_info(self, fps: float, entity_counts: dict[str, int]) -> None:
        self._fps = fps
        self._counts = dict(entity_counts or {})
        self._refresh()

    def update_speed(self, chosen: float, kept_up: float) -> None:
        """Show the chosen speed, and the speed reached when it fell short."""
        self._speed = format_speed(chosen)
        if kept_up < 0.95:
            self._speed = f"{format_speed(chosen * kept_up)} of {format_speed(chosen)}"
        self._refresh()

    def set_mode(self, add_mode: bool, paused: bool, selecting: bool = False) -> None:
        """Display current interaction mode."""
        if selecting:
            text = "Mode: Selecting"
        elif add_mode:
            text = "Mode: Add (click viewport to place)"
        elif paused:
            text = "Mode: Edit (click entity to select)"
        else:
            text = "Mode: Running"
        self.mode_label.text = text
        self._paused = paused
        self._refresh()

    def get_layout(self):
        return self.layout


__all__: list[str] = ["StatusDisplay"]
