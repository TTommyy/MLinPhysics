import math
from collections.abc import Callable

from kivy.graphics import Color, InstructionGroup, Line
from kivy.metrics import dp
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.label import Label
from kivy.utils import escape_markup

from physics_sim.core import LayoutRegion
from physics_sim.scene.model import KIND_FULL
from physics_sim.scene.records import ACTION_SAVED
from physics_sim.scene.trail_choice import TrailChoice
from physics_sim.ui.sections.base_section import BaseSection
from physics_sim.ui.utils import color_to_rgba, format_number, format_vector_for_display
from physics_sim.ui.widgets import (
    BUTTON_ACTIVE_COLOR,
    BUTTON_COLOR,
    MUTED_TEXT_COLOR,
    FlatButton,
    Panel,
    TextLabel,
    TrailButton,
    VerticalScroll,
    hbox,
)

PANEL_BG = (22, 160, 133)  # green sea
CARD_BG = (250, 250, 250)
SELECTED_CARD_BG = (255, 246, 191)
SAVED_CARD_BG = (205, 228, 248)
LOADED_CARD_BG = (207, 240, 215)
CONTENTS_BUTTON_COLOR = (90, 105, 120)
RECORD_BORDER_COLOR = (40, 50, 60)
RECORD_BORDER_WIDTH = 1.5
DASH_LENGTH = 8.0
DASH_GAP = 6.0

VIEW_ENTITIES = "entities"
VIEW_SCENES = "scenes"
HEADER_COLOR = (41, 128, 185)
LABEL_COLOR = (0, 120, 120)
FORCE_COLOR = (192, 57, 43)


def _vec(values) -> str:
    return format_vector_for_display(values).replace("[", "(").replace("]", ")")


def _rot_val(value) -> str:
    if isinstance(value, (list, tuple)):
        return _vec(value)
    return format_number(value)


class SelectableCard(ButtonBehavior, Panel):
    """An inventory card that can be clicked to select its entity."""

    entity_id: str = ""


def _dash_segments(x0, y0, x1, y1, dash, gap):
    """Dashes along a straight line, as ``[x, y, x, y]`` point lists."""
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0.0:
        return []
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    segments = []
    start = 0.0
    while start < length:
        end = min(start + dash, length)
        segments.append([x0 + ux * start, y0 + uy * start, x0 + ux * end, y0 + uy * end])
        start = end + gap
    return segments


class SceneRecordCard(Panel):
    """One save or load in the Scenes view.

    Background shows the action: blue for saves, green for loads. Border shows the
    scene kind: solid for full, dashed for partial. The contents line can be expanded.
    """

    def __init__(self, record, on_toggle, **kwargs):
        super().__init__(
            background_color=(
                SAVED_CARD_BG if record.action == ACTION_SAVED else LOADED_CARD_BG
            ),
            border_color=None,
            orientation="vertical",
            size_hint_y=None,
            padding=[dp(8), dp(6)],
            spacing=dp(2),
            **kwargs,
        )
        self.bind(minimum_height=self.setter("height"))
        self.record = record
        self.border_style = "solid" if record.kind == KIND_FULL else "dashed"
        self.border_group = InstructionGroup()
        self.canvas.after.add(self.border_group)
        self.bind(pos=self._draw_border, size=self._draw_border)
        self._draw_border()

        self.tag_label = TextLabel(
            record.tag_line(), font_size=13, bold=True
        )
        self.add_widget(self.tag_label)

        self.contents_button = FlatButton(
            record.contents_line(), color=CONTENTS_BUTTON_COLOR, height=dp(26)
        )
        self.contents_button.bind(on_release=lambda *_: on_toggle(self))
        self.add_widget(self.contents_button)

        self.detail_labels: list[TextLabel] = []
        if record.expanded:
            for line in record.detail_lines():
                label = TextLabel(line, font_size=11, color=MUTED_TEXT_COLOR)
                label.padding = [dp(14), 0]
                self.detail_labels.append(label)
                self.add_widget(label)

        self.author_label = TextLabel(
            record.author_line(), font_size=11, color=MUTED_TEXT_COLOR
        )
        self.add_widget(self.author_label)

    def _draw_border(self, *_):
        group = self.border_group
        group.clear()
        group.add(Color(*color_to_rgba(RECORD_BORDER_COLOR)))
        width = dp(RECORD_BORDER_WIDTH)
        # Not self.right or self.top: those are cached and can lag behind a size change.
        left, bottom = self.x, self.y
        right, top = left + self.width, bottom + self.height
        if self.border_style == "solid":
            group.add(
                Line(rectangle=(left, bottom, self.width, self.height), width=width)
            )
            return
        corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
        for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
            for points in _dash_segments(x0, y0, x1, y1, dp(DASH_LENGTH), dp(DASH_GAP)):
                group.add(Line(points=points, width=width))


class InventoryPanelSection(BaseSection):
    """Right panel section displaying the entity inventory with pagination."""

    def __init__(
        self, region: LayoutRegion | None = None, items_per_page: int = 5, **kwargs
    ):
        super().__init__(region, background_color=PANEL_BG, **kwargs)
        self.orientation = "vertical"
        self.padding = [dp(8), dp(8)]
        self.spacing = dp(6)

        self.current_page = 0
        self.items_per_page = max(1, int(items_per_page))
        self.total_pages = 1

        self._cached_inventory_data: list[dict] = []
        self._cached_page_entities: list[dict] = []
        self.card_widgets: list[Panel] = []

        self._selection = None
        self._on_selection_change = None

        self._trail_choice: TrailChoice | None = None
        self._on_trail_toggle: Callable[[str], None] | None = None
        self._trail_buttons: list[TrailButton] = []

        self.view = VIEW_ENTITIES
        self._scene_records: list = []
        self._other_view_page = 0
        self._view_before_selection = VIEW_ENTITIES

        self._build()
        self._refresh_page()

    # ------------------------------------------------------------------ build
    def _build(self):
        self.title_label = TextLabel(
            "INVENTORY", font_size=17, bold=True, color=(255, 255, 255)
        )
        self.add_widget(self.title_label)

        toggle = hbox(spacing=6, height=dp(30))
        self.entities_button = FlatButton("Entities", height=dp(30))
        self.entities_button.bind(on_release=lambda *_: self.set_view(VIEW_ENTITIES))
        self.scenes_button = FlatButton("Scenes", height=dp(30))
        self.scenes_button.bind(on_release=lambda *_: self.set_view(VIEW_SCENES))
        toggle.add_widget(self.entities_button)
        toggle.add_widget(self.scenes_button)
        self.add_widget(toggle)
        self._paint_toggle()

        self.summary_label = TextLabel(
            "Entities: 0", font_size=12, color=(240, 240, 240)
        )
        self.add_widget(self.summary_label)

        self.cards_scroll = VerticalScroll(spacing=8)
        self.add_widget(self.cards_scroll)

        row = hbox(spacing=6, height=dp(34))
        self.prev_button = FlatButton("Prev", size_hint_x=0.8)
        self.prev_button.bind(on_release=self._on_prev_page)
        self.page_label = Label(
            text="Page 1/1",
            color=(1, 1, 1, 1),
            font_size=13,
            bold=True,
            size_hint_x=1.2,
        )
        self.next_button = FlatButton("Next", size_hint_x=0.8)
        self.next_button.bind(on_release=self._on_next_page)
        row.add_widget(self.prev_button)
        row.add_widget(self.page_label)
        row.add_widget(self.next_button)
        self.add_widget(row)

    # ------------------------------------------------------------------ selection
    def set_selection_mode(self, selection, on_change=None) -> None:
        """Make cards selectable, or return to normal with ``selection=None``."""
        if selection is not None and self._selection is None:
            self._view_before_selection = self.view
        self._selection = selection
        self._on_selection_change = on_change
        self.entities_button.disabled = selection is not None
        self.scenes_button.disabled = selection is not None
        target = VIEW_ENTITIES if selection is not None else self._view_before_selection
        self.set_view(target)
        if self.view == VIEW_ENTITIES:
            self.current_page = 0
        self._recompute_pages()
        self._refresh_page()

    def _on_card_release(self, card: SelectableCard) -> None:
        self._selection.toggle_entity(card.entity_id)
        self._refresh_page()
        if self._on_selection_change:
            self._on_selection_change()

    # ------------------------------------------------------------------ trails
    def set_trail_choice(self, choice: TrailChoice, on_toggle: Callable[[str], None]) -> None:
        """Offer a Trail button on the cards of balls."""
        self._trail_choice = choice
        self._on_trail_toggle = on_toggle
        self._refresh_page()

    def refresh_trail_buttons(self) -> None:
        for button in self._trail_buttons:
            button.refresh()

    # ------------------------------------------------------------------ views
    def set_view(self, view: str) -> None:
        if view != self.view:
            self.view = view
            self.current_page, self._other_view_page = (
                self._other_view_page,
                self.current_page,
            )
            self._paint_toggle()
        self._update_page_from_cache()

    def set_scene_records(self, records: list) -> None:
        self._scene_records = records
        if self.view == VIEW_SCENES:
            self._recompute_pages()
            self._refresh_page()

    def _paint_toggle(self) -> None:
        showing_scenes = self.view == VIEW_SCENES
        self.entities_button.set_color(
            BUTTON_COLOR if showing_scenes else BUTTON_ACTIVE_COLOR
        )
        self.scenes_button.set_color(
            BUTTON_ACTIVE_COLOR if showing_scenes else BUTTON_COLOR
        )

    def _on_record_toggle(self, card: SceneRecordCard) -> None:
        card.record.expanded = not card.record.expanded
        self._refresh_page()

    # ------------------------------------------------------------------ paging
    def _on_prev_page(self, *_):
        if self.current_page > 0:
            self.current_page -= 1
            self._update_page_from_cache()

    def _on_next_page(self, *_):
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            self._update_page_from_cache()

    def go_to_page(self, page: int):
        self.current_page = max(0, min(int(page), self.total_pages - 1))
        self._update_page_from_cache()

    def _active_items(self) -> list:
        if self.view == VIEW_SCENES:
            return self._scene_records
        return self._cached_inventory_data

    def _recompute_pages(self):
        items = self._active_items()
        count = len(items)
        self.total_pages = max(
            1, (count + self.items_per_page - 1) // self.items_per_page
        )
        self.current_page = max(0, min(self.current_page, self.total_pages - 1))
        start = self.current_page * self.items_per_page
        end = min(start + self.items_per_page, count)
        self._cached_page_entities = items[start:end]

    def _update_page_from_cache(self):
        self._recompute_pages()
        self._refresh_page()
        self.cards_scroll.scroll_y = 1

    def render_with_data(self, inventory_data: list[dict]):
        self._cached_inventory_data = list(inventory_data or [])
        # A new card in place of a pressed one would lose the click
        is_pressed = any(button.state == "down" for button in self._trail_buttons)
        if self.view == VIEW_ENTITIES and not is_pressed:
            self._recompute_pages()
            self._refresh_page()

    # ------------------------------------------------------------------ cards
    def _refresh_page(self):
        count = len(self._active_items())
        showing_scenes = self.view == VIEW_SCENES
        self.title_label.text = "SCENES" if showing_scenes else "INVENTORY"
        if showing_scenes:
            self.summary_label.text = f"Records: {count}"
        elif self._selection is None:
            self.summary_label.text = f"Entities: {count}"
        else:
            self.summary_label.text = (
                f"All entities: {count} · selected: {self._selection.entity_count}"
            )
        self.page_label.text = f"Page {self.current_page + 1}/{self.total_pages}"
        self.prev_button.disabled = self.current_page <= 0
        self.next_button.disabled = self.current_page >= self.total_pages - 1

        content = self.cards_scroll.content
        content.clear_widgets()
        self.card_widgets = []
        self._trail_buttons = []
        if showing_scenes:
            for record in self._cached_page_entities:
                card = SceneRecordCard(record, self._on_record_toggle)
                self.card_widgets.append(card)
                content.add_widget(card)
            if not self._cached_page_entities:
                content.add_widget(
                    TextLabel(
                        "No scenes saved or loaded yet.",
                        font_size=12,
                        color=(240, 240, 240),
                    )
                )
            return

        if not self._cached_page_entities:
            content.add_widget(
                TextLabel(
                    "No dynamic entities in simulation.",
                    font_size=12,
                    color=(240, 240, 240),
                )
            )
            return

        for idx, data in enumerate(self._cached_page_entities):
            global_idx = self.current_page * self.items_per_page + idx + 1
            card = self._create_entity_card(global_idx, data)
            self.card_widgets.append(card)
            content.add_widget(card)

    def _field(self, label: str, value: str) -> Label:
        r, g, b = LABEL_COLOR
        hex_col = f"{r:02x}{g:02x}{b:02x}"
        markup = (
            f"[b][color={hex_col}]{escape_markup(label)}:[/color][/b] "
            f"{escape_markup(value)}"
        )
        lbl = TextLabel(markup, font_size=11)
        lbl.markup = True
        return lbl

    def _create_entity_card(self, index: int, data: dict) -> Panel:
        selecting = self._selection is not None
        entity_id = str(data.get("id", ""))
        picked = selecting and entity_id in self._selection.entity_ids
        card = (SelectableCard if selecting else Panel)(
            background_color=SELECTED_CARD_BG if picked else CARD_BG,
            border_color=(180, 180, 180),
            orientation="vertical",
            size_hint_y=None,
            padding=[dp(8), dp(6)],
            spacing=dp(2),
        )
        card.bind(minimum_height=card.setter("height"))
        if selecting:
            card.entity_id = entity_id
            card.bind(on_release=self._on_card_release)
        mark = ("[x]  " if picked else "[  ]  ") if selecting else ""

        card.add_widget(
            TextLabel(
                f"{mark}#{index}  {data.get('type', 'ENTITY')}",
                font_size=13,
                bold=True,
                color=HEADER_COLOR,
            )
        )
        card.add_widget(self._field("ID", str(data.get("id", ""))[:10]))
        if self._trail_choice is not None and not selecting and "enable_rotation" in data:
            # Only balls have it
            button = TrailButton(
                self._trail_choice, entity_id, self._on_trail_toggle, height=dp(26)
            )
            self._trail_buttons.append(button)
            card.add_widget(button)
        if "mass" in data:
            card.add_widget(self._field("Mass", f"{format_number(data['mass'])} kg"))
        if "radius" in data:
            card.add_widget(self._field("Radius", f"{format_number(data['radius'])} m"))
        if "width" in data:
            size = f"{format_number(data['width'])} x {format_number(data['height'])}"
            if "depth" in data:
                size += f" x {format_number(data['depth'])}"
            card.add_widget(self._field("Size", f"{size} m"))
        if "restitution" in data:
            card.add_widget(
                self._field("Restitution", format_number(data["restitution"]))
            )
        if "position" in data:
            card.add_widget(self._field("Pos", f"{_vec(data['position'])} m"))
        if "velocity" in data:
            card.add_widget(self._field("Vel", f"{_vec(data['velocity'])} m/s"))
        if "speed" in data:
            card.add_widget(
                self._field("Speed", f"{format_number(data['speed'])} m/s")
            )
        if "acceleration" in data:
            card.add_widget(self._field("Acc", f"{_vec(data['acceleration'])} m/s²"))
        if data.get("enable_rotation"):
            if "angular_velocity" in data:
                card.add_widget(
                    self._field("AngVel", f"{_rot_val(data['angular_velocity'])} rad/s")
                )
            if "orientation" in data:
                card.add_widget(
                    self._field("Orient", f"{_rot_val(data['orientation'])} rad")
                )

        forces = data.get("applied_forces", [])
        if forces:
            card.add_widget(
                TextLabel("Forces:", font_size=12, bold=True, color=FORCE_COLOR)
            )
            for force in forces:
                card.add_widget(
                    TextLabel(
                        f"  • {force.get('name', '?')}: "
                        f"{format_number(force.get('magnitude', 0.0))} N "
                        f"{_vec(force.get('vector', (0.0, 0.0)))}",
                        font_size=11,
                        color=MUTED_TEXT_COLOR,
                    )
                )
        return card

    def on_mouse_scroll(self, x: int, y: int, scroll_x: int, scroll_y: int):
        pass

    def on_draw(self):
        pass


__all__: list[str] = ["InventoryPanelSection"]
