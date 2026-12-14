"""Connects scene saving and loading to the engine, panels and dialogs."""

import logging
import os
from pathlib import Path

from physics_sim.core import ImportReport, SceneData
from physics_sim.paths import default_author, ensure_scenes_dir, scenes_dir
from physics_sim.scene.codec import read_scene, write_scene
from physics_sim.scene.geometry import (
    MIN_HIT_PX,
    entities_in_circle,
    hit_test_2d,
    hit_test_3d,
    screen_positions,
)
from physics_sim.scene.model import (
    KIND_FULL,
    KIND_PARTIAL,
    SceneFileError,
    ball_ids,
    format_counts,
)
from physics_sim.scene.records import (
    ACTION_LOADED,
    ACTION_SAVED,
    SceneRecord,
    record_from_scene,
)
from physics_sim.scene.selection import SceneSelection
from physics_sim.ui.scene_file_dialog import SceneFileDialog

logger = logging.getLogger(__name__)

SELECTING_HINT = (
    "SELECTING · simulation paused · drag = circle · click = toggle · Esc = exit"
)


class SceneController:
    def __init__(self, simulator) -> None:
        self.sim = simulator
        self.selection: SceneSelection | None = None
        self.dialog: SceneFileDialog | None = None
        self._was_paused = False
        self.records: list[SceneRecord] = []
        self._last_dir: str | None = None
        self._last_author: str | None = None
        self._last_error = ""
        self._bind_callbacks()

    def _bind_callbacks(self) -> None:
        control = self.sim.control_section
        controls = control.scene_controls
        controls.on_save_full = self.request_save_full
        controls.on_save_partial = self.enter_editor
        controls.on_load = self.request_load

        panel = control.scene_selection_panel
        panel.on_select_all = self._select_all
        panel.on_clear = self._clear_selection
        panel.on_save = self.request_save_selection
        panel.on_cancel = self.exit_editor

        viewport = self.sim.viewport_section
        viewport.on_selection_click = self._on_viewport_click
        viewport.on_selection_circle = self._on_viewport_circle
        viewport.on_selection_preview = self._on_viewport_preview

    @property
    def is_editing(self) -> bool:
        return self.selection is not None

    @property
    def dialog_open(self) -> bool:
        return self.dialog is not None and self.dialog.is_open

    # ------------------------------------------------------------------ editor
    def enter_editor(self) -> None:
        if self.is_editing:
            return
        sim = self.sim
        self._was_paused = sim.engine.is_paused()
        if not self._was_paused:
            sim.pause()
        sim.control_section.placement_controls.set_add_mode(False)
        sim.set_add_mode(False)
        sim.entity_selector.clear_selection()
        sim.control_section.entity_editor.clear()

        self.selection = SceneSelection()
        self._apply_mode(True)
        sim.inventory_section.set_selection_mode(self.selection, self._on_changed)
        sim.force_manager_section.set_selection_mode(self.selection, self._on_changed)
        self._on_changed()
        sim.update_status()

    def exit_editor(self) -> None:
        if not self.is_editing:
            return
        sim = self.sim
        self.selection = None
        self._apply_mode(False)
        sim.inventory_section.set_selection_mode(None)
        sim.force_manager_section.set_selection_mode(None)
        if not self._was_paused:
            sim.pause()
        sim.refresh_inventory()
        sim.update_status()

    def _apply_mode(self, active: bool) -> None:
        control = self.sim.control_section
        control.display_controls.set_scene_locked(active)
        control.placement_controls.set_scene_locked(active)
        control.scene_controls.set_locked(active)
        control.show_scene_selection(active)
        viewport = self.sim.viewport_section
        viewport.selection_mode = active
        viewport.set_hint(SELECTING_HINT if active else "")
        viewport.renderer.set_selecting(active)

    def _on_changed(self) -> None:
        engine = self.sim.engine
        selection = self.selection
        all_selected = selection.entity_count == len(
            engine.get_render_data()
        ) and selection.force_count == len(engine.get_forces())
        self.sim.control_section.scene_selection_panel.update_counts(
            selection.entity_count, selection.force_count, all_selected
        )
        self.sim.refresh_inventory()
        self.sim.force_manager_section.refresh_selection()

    def _select_all(self) -> None:
        engine = self.sim.engine
        self.selection.select_all(
            (d["id"] for d in engine.get_render_data()), engine.get_forces()
        )
        self._on_changed()

    def _clear_selection(self) -> None:
        self.selection.clear()
        self._on_changed()

    # ------------------------------------------------------------------ viewport
    def _on_viewport_click(self, x: float, y: float) -> None:
        viewport = self.sim.viewport_section.renderer.viewport
        data = self.sim.engine.get_render_data()
        if viewport.dimensions == 3:
            hit = hit_test_3d(x, y, data, viewport)
        else:
            place_x, place_y = viewport.to_physics(x, y)
            hit = hit_test_2d(place_x, place_y, data, MIN_HIT_PX / viewport.pixels_per_unit)
        if hit is not None:
            self.selection.toggle_entity(hit)
            self._on_changed()

    def _ids_in_circle(self, cx: float, cy: float, radius: float) -> list[str]:
        viewport = self.sim.viewport_section.renderer.viewport
        points = screen_positions(self.sim.engine.get_render_data(), viewport)
        return entities_in_circle(points, cx, cy, radius)

    def _on_viewport_circle(self, cx: float, cy: float, radius: float) -> None:
        self.selection.add_entities(self._ids_in_circle(cx, cy, radius))
        self._on_changed()

    def _on_viewport_preview(self, cx: float, cy: float, radius: float) -> int:
        selected = self.selection.entity_ids
        return sum(1 for i in self._ids_in_circle(cx, cy, radius) if i not in selected)

    # ------------------------------------------------------------------ keyboard
    def handle_key(self, name: str) -> bool | None:
        """``True``: handled. ``False``: let text input have it. ``None``: no opinion."""
        if self.dialog_open:
            if name == "escape":
                self.dialog.dismiss()
                return True
            return False
        if self.is_editing:
            if name == "escape":
                self.exit_editor()
                return True
            if name in ("a", "space", "tab"):
                return True
        return None

    # ------------------------------------------------------------------ saving
    def _open_dialog(self, mode: str, on_confirm, trail_bytes: int = 0) -> None:
        start_dir = self._last_dir
        problem = ""
        if start_dir is None:
            try:
                start_dir = str(ensure_scenes_dir())
            except OSError:
                start_dir = str(Path.home())
                problem = f"Can't create {scenes_dir()}."
        author = default_author() if self._last_author is None else self._last_author
        self.dialog = SceneFileDialog(
            mode, start_dir, on_confirm, author=author, trail_bytes=trail_bytes
        )
        self.dialog.open()
        if problem:
            self.dialog.set_error(problem)

    def _add_record(self, action: str, path: str, scene: SceneData) -> None:
        self.records.insert(0, record_from_scene(action, path, scene))
        self.sim.inventory_section.set_scene_records(self.records)

    def request_save_full(self) -> None:
        self._open_dialog(
            "save_full",
            lambda path: self._confirm_save(path, KIND_FULL),
            self._trail_bytes(self.sim.engine.get_ball_states().ids),
        )

    def request_save_selection(self) -> None:
        balls = self.sim.engine.get_ball_states().ids
        selected = self.selection.entity_ids
        self._open_dialog(
            "save_partial",
            lambda path: self._confirm_save(path, KIND_PARTIAL),
            self._trail_bytes([i for i in balls if i in selected]),
        )

    def _trail_bytes(self, ids: list[str]) -> int:
        return self.sim.trails.recorder.saved_size(ids)

    def _confirm_save(self, path: str, kind: str) -> None:
        dialog = self.dialog
        if not self.save_to(path, kind, dialog.author_input.text, dialog.include_trails):
            self.dialog.set_error(self._last_error)
            return
        self._last_dir = os.path.dirname(path)
        self.dialog.dismiss()
        if kind == KIND_PARTIAL:
            self.exit_editor()

    def save_to(
        self, path: str, kind: str, author: str = "", include_trails: bool = False
    ) -> bool:
        sim = self.sim
        viewport = sim.viewport_section
        try:
            if kind == KIND_PARTIAL:
                scene = sim.engine.export_scene(
                    entity_ids=self.selection.entity_ids,
                    forces=self.selection.forces,
                    kind=KIND_PARTIAL,
                    sim_time=sim.simulation_time,
                    author=author,
                )
            else:
                scene = sim.engine.export_scene(
                    sim_time=sim.simulation_time, author=author
                )
            if include_trails:
                scene.trails = sim.trails.save(ball_ids(scene), kind)
            write_scene(path, scene)
        except (SceneFileError, ValueError) as exc:
            logger.error("Failed to save scene: %s", exc)
            self._last_error = str(exc)
            viewport.show_message(self._last_error, is_error=True)
            return False
        self._last_author = scene.author
        self._add_record(ACTION_SAVED, path, scene)
        counts = format_counts(len(scene.order), len(scene.forces))
        viewport.show_message(f"Saved {os.path.basename(path)}: {counts}.")
        return True

    # ------------------------------------------------------------------ loading
    def request_load(self) -> None:
        self._open_dialog("load", self.load_from)

    def load_from(self, path: str) -> bool:
        name = os.path.basename(path)
        try:
            scene = read_scene(path)
            if scene.kind == KIND_FULL:
                self.sim.apply_scene_replace(scene)
                ids = {i: i for i in ball_ids(scene)}
                self.sim.trails.restore(scene.trails, ids, replace=True)
                message = f"Loaded {name}. Scene replaced. Paused."
            else:
                message = self._merge(scene, name)
        except (SceneFileError, ValueError) as exc:
            logger.error("Failed to load scene: %s", exc)
            if self.dialog_open:
                self.dialog.set_error(str(exc))
            else:
                self.sim.viewport_section.show_message(str(exc), is_error=True)
            return False

        if not self.sim.engine.is_paused():
            self.sim.pause()
        self._add_record(ACTION_LOADED, path, scene)
        self._last_dir = os.path.dirname(path)
        if self.dialog_open:
            self.dialog.dismiss()
        self.sim.viewport_section.show_message(message)
        return True

    def _merge(self, scene: SceneData, name: str) -> str:
        engine = self.sim.engine
        if scene.dimensions != engine.dimensions:
            raise ValueError(
                f"Can't merge: {name} is {scene.dimensions}D and the current scene "
                f"is {engine.dimensions}D. Nothing was changed."
            )
        report = engine.import_scene(scene, "merge")
        skipped = set(report.skipped_ids)
        ids = {i: report.new_ids.get(i, i) for i in ball_ids(scene) if i not in skipped}
        self.sim.trails.restore(scene.trails, ids, replace=False)
        self.sim.refresh_after_merge()
        return f"Merged {name}: {_describe_merge(report)}. Paused."


def _describe_merge(report: ImportReport) -> str:
    parts = [f"{report.added} added"]
    if report.skipped_out_of_bounds:
        parts.append(f"{report.skipped_out_of_bounds} skipped (out of bounds)")
    if report.ids_reassigned:
        word = "ID" if report.ids_reassigned == 1 else "IDs"
        parts.append(f"{report.ids_reassigned} {word} reassigned")
    parts.extend(f"{name} replaced" for name in report.forces_replaced)
    parts.extend(f"{name} added" for name in report.forces_added)
    return ", ".join(parts)
