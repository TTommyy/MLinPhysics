"""Scene buttons, selection panel and file dialog."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import os
import sys
import tempfile
from pathlib import Path

from kivy.base import EventLoop

EventLoop.ensure_window()

sys.path.insert(0, "tests")
from scene_fixtures import make_scene

from physics_sim.entities import Ball, CircleObstacle
from physics_sim.scene.codec import write_scene
from physics_sim.ui.control_panel import (
    PlacementControls,
    SceneControls,
    SceneSelectionPanel,
    SpeedControls,
)
from physics_sim.ui.scene_file_dialog import SceneFileDialog
from physics_sim.ui.sections import ControlPanelSection


def _folder():
    folder = Path(tempfile.mkdtemp())
    write_scene(folder / "whole.pscene", make_scene(2, "full"))
    write_scene(folder / "part.pscene", make_scene(3, "partial"))
    (folder / "bad.pscene").write_bytes(b"nope")
    (folder / "other.txt").write_text("ignored")
    (folder / "sub").mkdir()
    return folder


def _dialog(mode, folder=None):
    folder = folder or _folder()
    calls = []
    return SceneFileDialog(mode, str(folder), calls.append), folder, calls


def check_save_button_disabled_when_empty():
    panel = SceneSelectionPanel()
    panel.update_counts(0, 0, False)
    assert panel.save_button.disabled
    panel.update_counts(0, 1, False)
    assert not panel.save_button.disabled
    panel.update_counts(1, 0, False)
    assert not panel.save_button.disabled


def check_counts_text():
    panel = SceneSelectionPanel()
    panel.update_counts(1, 2, False)
    assert panel.count_label.text == "Selected: 1 entity, 2 forces"
    panel.update_counts(12, 1, False)
    assert panel.count_label.text == "Selected: 12 entities, 1 force"


def check_select_all_disabled_when_all_selected():
    panel = SceneSelectionPanel()
    panel.update_counts(2, 1, True)
    assert panel.select_all_button.disabled
    panel.update_counts(1, 1, False)
    assert not panel.select_all_button.disabled


def check_panel_buttons_call_back():
    panel = SceneSelectionPanel()
    calls = []
    panel.on_select_all = lambda: calls.append("all")
    panel.on_clear = lambda: calls.append("clear")
    panel.on_save = lambda: calls.append("save")
    panel.on_cancel = lambda: calls.append("cancel")
    panel.update_counts(1, 0, False)
    for button in (panel.select_all_button, panel.clear_button, panel.save_button, panel.cancel_button):
        button.dispatch("on_release")
    assert calls == ["all", "clear", "save", "cancel"]


def check_scene_controls_lock_and_call_back():
    controls = SceneControls()
    calls = []
    controls.on_save_full = lambda: calls.append("full")
    controls.on_save_partial = lambda: calls.append("partial")
    controls.on_load = lambda: calls.append("load")
    for button in (controls.save_full_button, controls.save_partial_button, controls.load_button):
        button.dispatch("on_release")
    assert calls == ["full", "partial", "load"]
    controls.set_locked(True)
    assert controls.save_full_button.disabled
    assert controls.save_partial_button.disabled
    assert controls.load_button.disabled
    controls.set_locked(False)
    assert not controls.load_button.disabled


def check_panel_swaps_with_entity_editor():
    section = ControlPanelSection()
    editor = section.entity_editor.get_layout()
    panel = section.scene_selection_panel.get_layout()
    content = section.editor_scroll.content
    assert editor in content.children
    section.show_scene_selection(True)
    assert editor not in content.children
    assert panel in content.children
    assert section.editor_title.text == "SCENE SELECTION"
    section.show_scene_selection(False)
    assert editor in content.children
    assert panel not in content.children
    assert section.editor_title.text == "ENTITY EDITOR"


def check_tabs_show_one_page_at_a_time():
    section = ControlPanelSection()
    pages = {
        "Style": section.style_controls, "Speed": section.speed_controls, "Scene": section.scene_controls,
    }
    assert list(section.tabs.buttons) == list(pages) and section.tabs.current == "Style"
    for name in ("Scene", "Speed", "Style"):
        section.tabs.buttons[name].dispatch("on_release")
        shown = [other for other, page in pages.items() if page.get_layout() in section.tabs.walk(restrict=True)]
        assert shown == [name] and section.tabs.current == name


def check_placement_is_in_the_editor():
    section = ControlPanelSection()
    placement = section.placement_controls.get_layout()
    for _ in range(2):  # the same after selecting a scene
        assert section.editor_header.children[::-1] == [section.editor_title, placement]
        assert section.editor_scroll.content.children == [section.entity_editor.get_layout()]
        section.show_scene_selection(True)
        assert section.editor_header.children == [section.editor_title]
        section.show_scene_selection(False)


def check_every_tab_fits():
    from kivy.metrics import dp
    section = ControlPanelSection()
    section.size_hint = (None, None)
    section.size = (dp(226), dp(920))
    section.status_display.update_debug_info(60.0, {"BALL": 1000, "CIRCLE_OBSTACLE": 2})
    for name in section.tabs.buttons:
        section.tabs.show(name)
        for _ in range(5):
            EventLoop.idle()
            section.do_layout()
        scroll = next(w for w in section.tabs.walk(restrict=True) if type(w).__name__ == "VerticalScroll")
        assert 0 < scroll.content.height <= scroll.height, (name, scroll.content.height, scroll.height)


def check_status():
    status = ControlPanelSection().status_display
    assert status.summary_label.text == "0 FPS · 1x · no entities"
    status.update_debug_info(71.6, {"BALL": 5, "CIRCLE_OBSTACLE": 1, "RECTANGLE_OBSTACLE": 2})
    assert status.summary_label.text == "72 FPS · 1x · 5 balls, 1 circle, 2 rectangles"
    status.set_mode(add_mode=False, paused=True)
    assert " · paused · " in status.summary_label.text


def check_set_scene_locked():
    speed = SpeedControls()
    speed.set_scene_locked(True)
    assert speed.pause_button.disabled
    speed.set_scene_locked(False)
    assert not speed.pause_button.disabled
    placement = PlacementControls()
    placement.set_available_entity_types([Ball, CircleObstacle])
    placement.set_scene_locked(True)
    assert all(b.disabled for b in placement.type_buttons.values())
    placement.set_scene_locked(False)
    assert not any(b.disabled for b in placement.type_buttons.values())


def check_load_rows_show_kind_tags():
    dialog, folder, _ = _dialog("load")
    rows = dialog.file_rows
    assert "FULL" in rows[str(folder / "whole.pscene")].text
    assert "PARTIAL" in rows[str(folder / "part.pscene")].text
    assert "INVALID" in rows[str(folder / "bad.pscene")].text
    assert str(folder / "other.txt") not in rows
    assert "4 entities, 2 forces" in rows[str(folder / "whole.pscene")].text
    assert "3D" in rows[str(folder / "part.pscene")].text


def check_load_button_label_follows_file():
    dialog, folder, calls = _dialog("load")
    assert dialog.confirm_button.disabled
    dialog.select_file(str(folder / "whole.pscene"))
    assert dialog.confirm_button.text == "Replace Current Scene"
    assert not dialog.confirm_button.disabled
    assert dialog.message_label.text == "Replaces everything in the current scene."
    dialog.select_file(str(folder / "part.pscene"))
    assert dialog.confirm_button.text == "Merge Into Scene"
    assert dialog.message_label.text == "Adds these items to the current scene at their saved positions."
    dialog.confirm()
    assert calls == [str(folder / "part.pscene")]


def check_invalid_file_can_be_picked_to_see_error():
    dialog, folder, calls = _dialog("load")
    dialog.select_file(str(folder / "bad.pscene"))
    assert not dialog.confirm_button.disabled
    dialog.confirm()
    assert calls == [str(folder / "bad.pscene")]


def check_save_adds_extension():
    dialog, folder, calls = _dialog("save_full")
    dialog.name_input.text = "fresh"
    dialog.confirm()
    assert calls == [str(folder / "fresh.pscene")]


def check_overwrite_needs_second_confirm():
    dialog, folder, calls = _dialog("save_partial")
    dialog.name_input.text = "whole"
    assert dialog.confirm_button.text == "Save"
    dialog.confirm()
    assert calls == []
    assert dialog.confirm_button.text == "Overwrite"
    assert dialog.message_label.text == "whole.pscene already exists. Saving will overwrite it."
    dialog.confirm()
    assert calls == [str(folder / "whole.pscene")]


def check_editing_name_resets_overwrite():
    dialog, _, calls = _dialog("save_full")
    dialog.name_input.text = "whole"
    dialog.confirm()
    assert dialog.confirm_button.text == "Overwrite"
    dialog.name_input.text = "whole2"
    assert dialog.confirm_button.text == "Save"
    assert dialog.message_label.text == ""
    assert calls == []


def check_picking_a_row_fills_save_name():
    dialog, folder, _ = _dialog("save_full")
    dialog.select_file(str(folder / "whole.pscene"))
    assert dialog.name_input.text == "whole.pscene"


def check_blank_name_cannot_confirm():
    dialog, _, calls = _dialog("save_full")
    assert dialog.confirm_button.disabled
    dialog.name_input.text = "   "
    assert dialog.confirm_button.disabled
    dialog.confirm()
    assert calls == []


def check_name_cannot_escape_folder():
    dialog, folder, calls = _dialog("save_full")
    dialog.name_input.text = "../evil"
    dialog.confirm()
    assert calls == []
    assert dialog.message_label.text == "A file name can't contain a folder separator."


def check_error_stays_in_dialog():
    dialog, _, _ = _dialog("load")
    dialog.open()
    dialog.set_error("Nope.")
    assert dialog.is_open
    assert dialog.message_label.text == "Nope."
    dialog.dismiss()
    assert not dialog.is_open


def check_folder_navigation():
    dialog, folder, _ = _dialog("load")
    dialog.open_directory(str(folder / "sub"))
    assert dialog.current_dir == str(folder / "sub")
    assert dialog.file_rows == {}
    dialog.open_directory(str(folder))
    assert str(folder / "whole.pscene") in dialog.file_rows


def check_navigating_clears_picked_file():
    dialog, folder, _ = _dialog("load")
    dialog.select_file(str(folder / "whole.pscene"))
    dialog.open_directory(str(folder / "sub"))
    assert dialog.confirm_button.disabled
    assert dialog.confirm_button.text == "Load"


def check_unreadable_folder_shows_message():
    dialog, folder, _ = _dialog("load")
    missing = str(folder / "not-here")
    dialog.open_directory(missing)
    assert dialog.current_dir == str(folder)
    assert "Can't open" in dialog.message_label.text


def check_dialog_does_not_auto_dismiss():
    dialog, _, _ = _dialog("load")
    assert dialog.popup.auto_dismiss is False


def check_titles():
    assert _dialog("save_full")[0].popup.title == "Save Full Scene"
    assert _dialog("save_partial")[0].popup.title == "Save Partial Scene"
    assert _dialog("load")[0].popup.title == "Load Scene"
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
