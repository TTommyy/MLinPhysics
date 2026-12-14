"""Connects recorded trails to the panels and the renderer."""

from collections.abc import Iterable

from physics_sim.core import SavedTrails, ShownTrails
from physics_sim.scene.model import KIND_FULL
from physics_sim.scene.trail_choice import TRAILS_OFF, TrailChoice
from physics_sim.simulation.trail_recorder import TrailRecorder
from physics_sim.view_styles import TRAIL_STYLES

BYTES_PER_MB = 1_000_000


class TrailController:
    def __init__(self, simulator) -> None:
        self.sim = simulator
        self.recorder = TrailRecorder(simulator.settings.trails.memory_mb * BYTES_PER_MB)
        self.choice = TrailChoice()
        self._bind_callbacks()
        self._show_choice()
        self._show_style()

    def _bind_callbacks(self) -> None:
        display = self.sim.control_section.display_controls
        display.on_trails_toggle = self._next_mode
        display.on_trail_style_change = self._next_style
        display.on_clear_trails = self.clear
        self.sim.inventory_section.set_trail_choice(self.choice, self._toggle)
        self.sim.control_section.entity_editor.set_trail_choice(self.choice, self._toggle)

    # ------------------------------------------------------------------ drawing
    def shown(self, entities: list[dict], step: float) -> ShownTrails | None:
        """What to draw at this step, for the balls in the render data."""
        if self.choice.mode == TRAILS_OFF:
            return None
        colors = {
            data["id"]: data["color"]
            for data in entities
            if "enable_rotation" in data and self.choice.is_on(data["id"])  # only balls have it
        }
        if not colors:
            return None
        return ShownTrails(self.recorder, colors, step, self.sim.settings.timestep)

    # ------------------------------------------------------------------ forgetting
    def clear(self) -> None:
        """Forget what was recorded."""
        self.recorder.clear()

    def forget(self, ball_id: str) -> None:
        """Call this for every removed ball, or a new one with its id gets its trail."""
        self.recorder.forget(ball_id)
        self.choice.forget(ball_id)

    def reset(self) -> None:
        """Start again for other entities. The mode and the style stay."""
        self.clear()
        self.choice.chosen.clear()
        self._show_choice()

    # ------------------------------------------------------------------ scene files
    def save(self, ids: Iterable[str], kind: str) -> SavedTrails:
        """The trails of these balls, and which of them are chosen."""
        ids = set(ids)
        return SavedTrails(
            chosen=sorted(self.choice.chosen & ids),
            blocks=self.recorder.saved_blocks(ids),
            mode=self.choice.mode if kind == KIND_FULL else None,
        )

    def restore(self, saved: SavedTrails | None, ids: dict[str, str], replace: bool) -> None:
        """Add saved trails, or replace the current ones.

        ``ids`` maps saved ids to current ones, and others are left out.
        """
        if replace:
            self.clear()
            self.choice.chosen.clear()
        if saved is not None:
            self.recorder.load(saved.blocks, ids)
            self.choice.chosen.update(ids[i] for i in saved.chosen if i in ids)
            if replace and saved.mode is not None:
                self.choice.mode = saved.mode
        self._show_choice()

    # ------------------------------------------------------------------ input
    def handle_key(self, name: str) -> bool:
        if name != "t":
            return False
        self._next_mode()
        return True

    def _next_mode(self) -> None:
        self.choice.next_mode()
        self._show_choice()

    def _toggle(self, ball_id: str) -> None:
        self.choice.toggle(ball_id)
        self._show_choice()

    def _next_style(self) -> None:
        renderer = self.sim.viewport_section.renderer
        index = TRAIL_STYLES.index(renderer.trails.get_name()) + 1
        renderer.set_trail_style(TRAIL_STYLES[index % len(TRAIL_STYLES)])
        self._show_style()

    # ------------------------------------------------------------------ panels
    def _show_choice(self) -> None:
        control = self.sim.control_section
        control.display_controls.set_trail_mode(self.choice.mode)
        control.entity_editor.refresh_trail_button()
        self.sim.inventory_section.refresh_trail_buttons()

    def _show_style(self) -> None:
        self.sim.control_section.display_controls.set_trail_style(
            self.sim.viewport_section.renderer.trails.get_name()
        )
