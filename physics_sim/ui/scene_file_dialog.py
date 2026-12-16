"""Popup for choosing where to save a scene, or which scene to load."""

import os
from collections.abc import Callable
from pathlib import Path

from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.popup import Popup

from physics_sim.scene.codec import ensure_scene_extension, read_scene_summary
from physics_sim.scene.model import (
    KIND_FULL,
    SCENE_EXTENSION,
    SceneFileError,
    SceneSummary,
    format_counts,
    format_size,
)
from physics_sim.ui.widgets import (
    BUTTON_ACTIVE_COLOR,
    BUTTON_COLOR,
    BUTTON_DANGER_COLOR,
    MUTED_TEXT_COLOR,
    FlatButton,
    InputField,
    TextLabel,
    VerticalScroll,
    hbox,
)

TITLES = {
    "save_full": "Save Full Scene",
    "save_partial": "Save Partial Scene",
    "load": "Load Scene",
}
PICKED_ROW_COLOR = (41, 128, 185)
ERROR_TEXT_COLOR = (255, 170, 160)
WARNING_TEXT_COLOR = (255, 225, 140)
INFO_TEXT_COLOR = (225, 225, 225)


class SceneFileDialog:
    def __init__(
        self,
        mode: str,
        start_dir: str,
        on_confirm: Callable[[str], None],
        author: str = "",
        trail_bytes: int = 0,
    ) -> None:
        self.mode = mode
        self.on_confirm = on_confirm
        self.on_dismissed: Callable[[], None] | None = None
        self.is_open = False
        self.is_load = mode == "load"
        self.current_dir = ""
        self.file_rows: dict[str, FlatButton] = {}
        self._summaries: dict[str, SceneSummary | None] = {}
        self._picked: str | None = None
        self._overwrite_armed = False
        self.include_trails = False
        self._trail_bytes = trail_bytes
        self.trails_button: FlatButton | None = None  # only if there are trails to save

        root = BoxLayout(orientation="vertical", spacing=dp(6), padding=dp(6))
        self.path_label = TextLabel("", font_size=12, color=INFO_TEXT_COLOR)
        root.add_widget(self.path_label)
        self.list_scroll = VerticalScroll(spacing=2)
        root.add_widget(self.list_scroll)

        self.name_input = InputField(hint_text="Scene name")
        self.name_input.bind(text=self._on_name_changed)
        self.name_input.bind(on_text_validate=lambda *_: self.confirm())
        self.author_input = InputField(text=author, hint_text="Author (optional)")
        self.author_input.bind(on_text_validate=lambda *_: self.confirm())
        if not self.is_load:
            root.add_widget(self.name_input)
            root.add_widget(self.author_input)
        if trail_bytes:
            self.trails_button = FlatButton()
            self.trails_button.bind(on_release=self._toggle_trails)
            root.add_widget(self.trails_button)
            self._show_include_trails()

        self.message_label = TextLabel("", font_size=12, color=INFO_TEXT_COLOR)
        root.add_widget(self.message_label)

        buttons = hbox(spacing=6)
        cancel = FlatButton("Cancel", color=MUTED_TEXT_COLOR)
        cancel.bind(on_release=lambda *_: self.dismiss())
        self.confirm_button = FlatButton("", color=BUTTON_ACTIVE_COLOR)
        self.confirm_button.bind(on_release=lambda *_: self.confirm())
        buttons.add_widget(cancel)
        buttons.add_widget(self.confirm_button)
        root.add_widget(buttons)

        self.popup = Popup(
            title=TITLES[mode],
            content=root,
            size_hint=(0.6, 0.75),
            auto_dismiss=False,
        )

        if not self._show_directory(start_dir):
            self._show_directory(str(Path.home()))
        self._update_confirm_button()

    # ------------------------------------------------------------------ open / close
    def open(self) -> None:
        self.is_open = True
        self.popup.open()
        if not self.is_load:
            self.name_input.focus = True

    def dismiss(self) -> None:
        if not self.is_open:
            return
        self.is_open = False
        self.name_input.focus = False
        self.popup.dismiss()
        if self.on_dismissed:
            self.on_dismissed()

    # ------------------------------------------------------------------ folder list
    def open_directory(self, path: str) -> None:
        if not self._show_directory(path):
            self._set_message(
                f"Can't open {os.path.basename(path) or path}.", ERROR_TEXT_COLOR
            )

    def _show_directory(self, path: str) -> bool:
        try:
            with os.scandir(path) as entries:
                listed = [e for e in entries if not e.name.startswith(".")]
            folders = sorted(e.name for e in listed if e.is_dir())
            files = sorted(
                e.name
                for e in listed
                if e.is_file() and e.name.lower().endswith(SCENE_EXTENSION)
            )
        except OSError:
            return False

        self.current_dir = path
        self.path_label.text = path
        self._picked = None
        self._overwrite_armed = False
        self.file_rows = {}
        self._summaries = {}
        self._set_message("")

        content = self.list_scroll.content
        content.clear_widgets()
        parent = os.path.dirname(path.rstrip(os.sep)) or os.sep
        if parent != path:
            content.add_widget(self._folder_row("Up", parent))
        for name in folders:
            content.add_widget(self._folder_row(f"{name}/", os.path.join(path, name)))
        for name in files:
            content.add_widget(self._file_row(name))
        self._update_confirm_button()
        return True

    def _folder_row(self, text: str, target: str) -> FlatButton:
        row = FlatButton(text, height=dp(28), color=MUTED_TEXT_COLOR)
        row.bind(on_release=lambda *_: self.open_directory(target))
        return row

    def _file_row(self, name: str) -> FlatButton:
        path = os.path.join(self.current_dir, name)
        try:
            summary = read_scene_summary(path)
            detail = (
                f"{summary.kind.upper()}   {name}   "
                f"{format_counts(summary.entity_count, summary.force_count)}"
                f" · {summary.dimensions}D"
            )
        except SceneFileError:
            summary = None
            detail = f"INVALID   {name}"
        self._summaries[path] = summary
        row = FlatButton(detail, height=dp(28))
        row.bind(on_release=lambda *_: self.select_file(path))
        self.file_rows[path] = row
        return row

    def select_file(self, path: str) -> None:
        self._picked = path
        for row_path, row in self.file_rows.items():
            row.set_color(PICKED_ROW_COLOR if row_path == path else BUTTON_COLOR)
        if self.is_load:
            summary = self._summaries.get(path)
            if summary is None:
                self._set_message("")
            elif summary.kind == KIND_FULL:
                self._set_message("Replaces everything in the current scene.")
            else:
                self._set_message(
                    "Adds these items to the current scene at their saved positions."
                )
            self._update_confirm_button()
        else:
            self.name_input.text = os.path.basename(path)

    # ------------------------------------------------------------------ trails
    def _toggle_trails(self, *_) -> None:
        self.include_trails = not self.include_trails
        self._show_include_trails()

    def _show_include_trails(self) -> None:
        state = "ON" if self.include_trails else "OFF"
        self.trails_button.text = f"Include trails: {state} ({format_size(self._trail_bytes)})"
        self.trails_button.set_color(BUTTON_ACTIVE_COLOR if self.include_trails else BUTTON_COLOR)

    # ------------------------------------------------------------------ confirm
    def _on_name_changed(self, *_):
        self._overwrite_armed = False
        self._set_message("")
        self._update_confirm_button()

    def _update_confirm_button(self) -> None:
        button = self.confirm_button
        if self.is_load:
            summary = self._summaries.get(self._picked) if self._picked else None
            if summary is None:
                button.text = "Load"
            elif summary.kind == KIND_FULL:
                button.text = "Replace Current Scene"
            else:
                button.text = "Merge Into Scene"
            button.disabled = self._picked is None
            return
        button.text = "Overwrite" if self._overwrite_armed else "Save"
        button.set_color(
            BUTTON_DANGER_COLOR if self._overwrite_armed else BUTTON_ACTIVE_COLOR
        )
        button.disabled = not self.name_input.text.strip()

    def confirm(self) -> None:
        if self.confirm_button.disabled:
            return
        if self.is_load:
            self.on_confirm(self._picked)
            return
        name = self.name_input.text.strip()
        if "/" in name or "\\" in name or os.sep in name:
            self._set_message(
                "A file name can't contain a folder separator.", ERROR_TEXT_COLOR
            )
            return
        path = ensure_scene_extension(os.path.join(self.current_dir, name))
        if os.path.exists(path) and not self._overwrite_armed:
            self._overwrite_armed = True
            self._set_message(
                f"{os.path.basename(path)} already exists. Saving will overwrite it.",
                WARNING_TEXT_COLOR,
            )
            self._update_confirm_button()
            return
        self.on_confirm(path)

    # ------------------------------------------------------------------ messages
    def set_error(self, text: str) -> None:
        self._set_message(text, ERROR_TEXT_COLOR)

    def _set_message(self, text: str, color=INFO_TEXT_COLOR) -> None:
        self.message_label.text = text
        self.message_label.color = (color[0] / 255, color[1] / 255, color[2] / 255, 1)


__all__: list[str] = ["SceneFileDialog"]
