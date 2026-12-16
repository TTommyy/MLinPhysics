from kivy.metrics import dp

from physics_sim.core import LayoutRegion
from physics_sim.ui.control_panel import (
    EntityEditorPanel,
    PlacementControls,
    SceneControls,
    SceneSelectionPanel,
    SpeedControls,
    StatusDisplay,
    StyleControls,
)
from physics_sim.ui.sections.base_section import BaseSection
from physics_sim.ui.widgets import Panel, Tabs, TextLabel, VerticalScroll, vbox

SPLIT_PCT = 0.5

CONTROLS_BG = (176, 196, 222)  # light steel blue
EDITOR_BG = (245, 245, 245)  # white smoke


class ControlPanelSection(BaseSection):
    """Left control panel: tabs and status (top), and the entity editor (bottom).

    Both halves are scrollable so all widgets stay reachable regardless of
    the window size and never overlap each other.
    """

    def __init__(self, control_region: LayoutRegion | None = None, **kwargs):
        super().__init__(control_region, background_color=EDITOR_BG, **kwargs)
        self.orientation = "vertical"

        self.placement_controls = PlacementControls()
        self.style_controls = StyleControls()
        self.speed_controls = SpeedControls()
        self.status_display = StatusDisplay()
        self.entity_editor = EntityEditorPanel()
        self.scene_controls = SceneControls()
        self.scene_selection_panel = SceneSelectionPanel()

        # --- Controls (top half)
        self.controls_panel = Panel(
            background_color=CONTROLS_BG,
            border_color=(120, 120, 120),
            orientation="vertical",
            size_hint_y=SPLIT_PCT,
        )
        self.tabs = Tabs({
            "Style": self.style_controls.get_layout(),
            "Speed": self.speed_controls.get_layout(),
            "Scene": self.scene_controls.get_layout(),
        })
        self.controls_panel.add_widget(self.tabs)
        status = self.status_display.get_layout()
        status.padding = [dp(10), dp(5)]
        self.controls_panel.add_widget(status)

        # --- Entity editor (bottom half)
        self.editor_panel = Panel(
            background_color=EDITOR_BG,
            border_color=(120, 120, 120),
            orientation="vertical",
            size_hint_y=1 - SPLIT_PCT,
        )
        # Not scrolled with the values below
        self.editor_header = vbox(spacing=6, padding=[dp(10), dp(8), dp(10), 0])
        self.editor_title = TextLabel("ENTITY EDITOR", font_size=17, bold=True)
        self.editor_header.add_widget(self.editor_title)
        self.editor_header.add_widget(self.placement_controls.get_layout())
        self.editor_panel.add_widget(self.editor_header)
        self.editor_scroll = VerticalScroll(spacing=6, padding=[dp(10), dp(8)])
        self.editor_scroll.content.add_widget(self.entity_editor.get_layout())
        self.editor_panel.add_widget(self.editor_scroll)

        self.add_widget(self.controls_panel)
        self.add_widget(self.editor_panel)

    def show_scene_selection(self, active: bool) -> None:
        """Swap the Entity Editor for the scene selection controls, or back."""
        placement = self.placement_controls.get_layout()
        self.editor_header.remove_widget(placement)
        if not active:
            self.editor_header.add_widget(placement)
        panel = self.scene_selection_panel if active else self.entity_editor
        self.editor_scroll.content.clear_widgets()
        self.editor_scroll.content.add_widget(panel.get_layout())
        self.editor_title.text = "SCENE SELECTION" if active else "ENTITY EDITOR"

    def update_status(
        self,
        add_mode: bool | None = None,
        paused: bool | None = None,
        selecting: bool = False,
    ):
        """Refresh the status/mode indicator."""
        if add_mode is None:
            add_mode = self.placement_controls.add_mode
        if paused is None:
            paused = self.speed_controls.is_paused
        self.status_display.set_mode(add_mode, paused, selecting)

    def on_draw(self):
        """Kept for API compatibility (Kivy widgets draw themselves)."""
        pass


__all__: list[str] = ["ControlPanelSection"]
