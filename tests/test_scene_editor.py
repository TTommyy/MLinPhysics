"""The partial scene editor, keyboard handling and saving, driven through Simulator."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import os
import tempfile

import numpy as np

from physics_sim import (
    Ball,
    DragForce,
    LinearGravityForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
    SimulationConfig,
    Simulator,
)
from physics_sim.scene.codec import read_scene
from physics_sim.scene.geometry import screen_positions

ESC, TAB, SPACE, KEY_A, KEY_F, KEY_G = 27, 9, 32, 97, 102, 103
DRAG = DragForce.get_name()


def _sim(dims=2):
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    bounds = (12.0, 8.0, 6.0)[:dims]
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=bounds))
    sim.setup()
    for name, x in (("a", 2.0), ("b", 4.0), ("c", 10.0)):
        sim.engine.add_entity(
            Ball(np.array([x, 3.0, 3.0][:dims]), np.array([1.0, 0.0, 0.0][:dims]), entity_id=name, radius=0.3)
        )
    sim.engine.add_entity(
        RectangleObstacle(
            np.array([7.0, 6.0, 3.0][:dims]), width=2.0, height=1.0,
            depth=1.0 if dims == 3 else None, entity_id="r",
        )
    )
    sim.engine.add_force(LinearGravityForce())
    sim.engine.add_force(DragForce())
    sim.force_manager_section.update_active_forces(sim.engine.get_forces())
    sim.refresh_inventory()
    return sim


def _screen(sim, entity_id):
    viewport = sim.viewport_section.renderer.viewport
    points = screen_positions(sim.engine.get_render_data(), viewport)
    return next((x, y) for i, x, y in points if i == entity_id)


def _click(sim, x, y):
    touch = FakeTouch(x, y)
    viewport = sim.viewport_section
    assert viewport.on_touch_down(touch)
    viewport.on_touch_up(touch)


def _click_entity(sim, entity_id):
    _click(sim, *_screen(sim, entity_id))


def _drag(sim, x, y, radius):
    touch = FakeTouch(x, y)
    viewport = sim.viewport_section
    viewport.on_touch_down(touch)
    touch.move(x + radius, y)
    viewport.on_touch_move(touch)
    viewport.on_touch_up(touch)


def _key(sim, code):
    return sim._on_window_key_down(None, code, 0, "", [])


def _ids(sim):
    return sim.scene.selection.entity_ids


def check_enter_pauses_and_exit_restores_running():
    sim = _sim()
    sim.scene.enter_editor()
    assert sim.scene.is_editing
    assert sim.engine.is_paused()
    assert sim.viewport_section.renderer.is_paused()
    sim.scene.exit_editor()
    assert not sim.scene.is_editing
    assert not sim.engine.is_paused()
    assert not sim.viewport_section.renderer.is_paused()
    assert not sim.control_section.display_controls.is_paused


def check_enter_while_paused_stays_paused_on_exit():
    sim = _sim()
    sim.pause()
    sim.scene.enter_editor()
    sim.scene.exit_editor()
    assert sim.engine.is_paused()


def check_enter_clears_add_mode_and_entity_editor():
    sim = _sim()
    sim.control_section.placement_controls.set_add_mode(True)
    sim.set_add_mode(True)
    sim.scene.enter_editor()
    assert sim.add_mode is False
    assert sim.control_section.placement_controls.add_mode is False
    assert sim.control_section.entity_editor.mode != "add"


def check_starts_with_empty_selection():
    sim = _sim()
    sim.scene.enter_editor()
    assert sim.scene.selection.is_empty
    panel = sim.control_section.scene_selection_panel
    assert panel.count_label.text == "Selected: 0 entities, 0 forces"
    assert panel.save_button.disabled


def check_locks_applied_and_released():
    sim = _sim()
    control = sim.control_section
    locked = [
        control.display_controls.dimension_button,
        control.display_controls.pause_button,
        control.placement_controls.add_mode_button,
        control.placement_controls.object_type_button,
        control.scene_controls.save_full_button,
        control.scene_controls.save_partial_button,
        control.scene_controls.load_button,
    ]
    sim.scene.enter_editor()
    assert all(b.disabled for b in locked)
    assert not control.display_controls.grid_button.disabled
    assert not control.display_controls.forces_button.disabled
    assert sim.viewport_section.selection_mode
    assert control.editor_title.text == "SCENE SELECTION"
    assert control.status_display.mode_label.text == "Mode: Selecting"
    sim.scene.exit_editor()
    assert not any(b.disabled for b in locked)
    assert not sim.viewport_section.selection_mode
    assert control.editor_title.text == "ENTITY EDITOR"
    assert control.status_display.mode_label.text == "Mode: Running"


def check_save_partial_button_opens_editor():
    sim = _sim()
    sim.control_section.scene_controls.save_partial_button.dispatch("on_release")
    assert sim.scene.is_editing


def check_panel_cancel_closes_editor():
    sim = _sim()
    sim.scene.enter_editor()
    sim.control_section.scene_selection_panel.cancel_button.dispatch("on_release")
    assert not sim.scene.is_editing


def check_viewport_click_toggles_entity_2d():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    assert _ids(sim) == {"a"}
    _click_entity(sim, "r")
    assert _ids(sim) == {"a", "r"}
    _click_entity(sim, "a")
    assert _ids(sim) == {"r"}


def check_viewport_click_toggles_entity_3d():
    sim = _sim(3)
    sim.scene.enter_editor()
    _click_entity(sim, "c")
    assert _ids(sim) == {"c"}


def check_rectangle_corner_is_clickable():
    sim = _sim()
    sim.scene.enter_editor()
    viewport = sim.viewport_section.renderer.viewport
    _click(sim, *viewport.to_screen(np.array([7.9, 6.4])))
    assert _ids(sim) == {"r"}


def check_viewport_click_on_empty_space_keeps_selection():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    viewport = sim.viewport_section.renderer.viewport
    _click(sim, *viewport.to_screen(np.array([11.5, 0.5])))
    assert _ids(sim) == {"a"}


def check_circle_adds_and_does_not_remove():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    x, y = _screen(sim, "b")
    renderer = sim.viewport_section.renderer
    # Reaches a and b (2 units away), not c.
    _drag(sim, x, y, renderer.viewport.pixels_per_unit * 2.5)
    assert _ids(sim) == {"a", "b"}


def check_circle_works_in_3d_through_depth():
    sim = _sim(3)
    sim.scene.enter_editor()
    x, y = _screen(sim, "a")
    _drag(sim, x, y, 8.0)
    assert "a" in _ids(sim)


def check_preview_count_matches_circle():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    x, y = _screen(sim, "b")
    radius = sim.viewport_section.renderer.viewport.pixels_per_unit * 2.5
    assert sim.viewport_section.on_selection_preview(x, y, radius) == 1
    assert _ids(sim) == {"a"}


def check_inventory_lists_all_and_card_toggles():
    sim = _sim()
    sim.scene.enter_editor()
    inventory = sim.inventory_section
    assert inventory.summary_label.text == "All entities: 4 · selected: 0"
    card = next(c for c in inventory.card_widgets if c.entity_id == "r")
    card.dispatch("on_release")
    assert _ids(sim) == {"r"}
    sim.on_draw()
    assert sim.viewport_section.renderer.selected_entity_ids == {"r"}
    assert sim.control_section.scene_selection_panel.count_label.text == "Selected: 1 entity, 0 forces"


def check_viewport_selection_updates_inventory():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    assert sim.inventory_section.summary_label.text == "All entities: 4 · selected: 1"


def check_force_row_updates_counts():
    sim = _sim()
    sim.scene.enter_editor()
    sim.force_manager_section.selection_rows[DRAG].dispatch("on_release")
    assert sim.control_section.scene_selection_panel.count_label.text == "Selected: 0 entities, 1 force"


def check_select_all_and_clear():
    sim = _sim()
    sim.scene.enter_editor()
    panel = sim.control_section.scene_selection_panel
    panel.select_all_button.dispatch("on_release")
    assert sim.scene.selection.entity_count == 4
    assert sim.scene.selection.force_count == 2
    assert panel.select_all_button.disabled
    assert "[x]" in sim.force_manager_section.selection_rows[DRAG].text
    panel.clear_button.dispatch("on_release")
    assert sim.scene.selection.is_empty
    assert not panel.select_all_button.disabled
    assert "[x]" not in sim.force_manager_section.selection_rows[DRAG].text


def check_entity_editor_not_loaded_in_editor():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.on_mouse_press(*_screen(sim, "a"))
    assert sim.control_section.entity_editor.entity_instance is None


def check_inventory_timer_does_not_rebuild_while_editing():
    sim = _sim()
    sim.scene.enter_editor()
    calls = []
    sim.inventory_section.render_with_data = lambda data: calls.append(data)
    sim.on_update(100.0)
    assert calls == []


def check_inventory_returns_to_normal_on_exit():
    sim = _sim()
    sim.scene.enter_editor()
    sim.scene.exit_editor()
    assert sim.inventory_section.summary_label.text == "Entities: 3"
    assert sim.force_manager_section.title_label.text == "FORCE MANAGER"


def check_selection_highlight_clears_on_exit():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.scene.exit_editor()
    sim.on_draw()
    assert sim.viewport_section.renderer.selected_entity_ids == set()


def check_shows_hint_on_entry_and_hides_on_exit():
    sim = _sim()
    sim.scene.enter_editor()
    hint = sim.viewport_section.hint_label
    assert hint.text == "SELECTING · simulation paused · drag = circle · click = toggle · Esc = exit"
    assert hint.opacity == 1
    assert len(sim.viewport_section.renderer.layers.selection.children) > 0
    sim.scene.exit_editor()
    assert hint.opacity == 0
    assert len(sim.viewport_section.renderer.layers.selection.children) == 0


# ---------------------------------------------------------------- keyboard
def check_escape_in_editor_closes_it_without_quitting():
    sim = _sim()
    closed = []
    sim.close = lambda: closed.append(1)
    sim.scene.enter_editor()
    assert _key(sim, ESC) is True
    assert not sim.scene.is_editing
    assert closed == []


def check_space_and_a_ignored_in_editor():
    sim = _sim()
    sim.scene.enter_editor()
    for code in (SPACE, KEY_A, TAB):
        assert _key(sim, code) is True
    assert sim.engine.is_paused()
    assert sim.add_mode is False


def check_g_still_works_in_editor():
    sim = _sim()
    sim.scene.enter_editor()
    before = sim.viewport_section.renderer.show_grid
    _key(sim, KEY_G)
    assert sim.viewport_section.renderer.show_grid != before


def check_dialog_keys_do_not_fire_shortcuts():
    sim = _sim()
    before = sim.viewport_section.renderer.show_grid
    forces_before = sim.viewport_section.renderer.show_forces
    paused_before = sim.engine.is_paused()
    sim.scene.request_save_full()
    assert sim.scene.dialog_open
    for code in (KEY_G, KEY_F, KEY_A, SPACE, TAB):
        assert _key(sim, code) is False
    assert sim.viewport_section.renderer.show_grid == before
    assert sim.viewport_section.renderer.show_forces == forces_before
    assert sim.engine.is_paused() == paused_before
    assert sim.add_mode is False


def check_escape_closes_dialog_and_keeps_editor():
    sim = _sim()
    closed = []
    sim.close = lambda: closed.append(1)
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.scene.request_save_selection()
    assert _key(sim, ESC) is True
    assert not sim.scene.dialog_open
    assert sim.scene.is_editing
    assert _ids(sim) == {"a"}
    assert closed == []


def check_escape_closes_full_save_dialog_without_quitting():
    sim = _sim()
    closed = []
    sim.close = lambda: closed.append(1)
    sim.scene.request_save_full()
    assert _key(sim, ESC) is True
    assert not sim.scene.dialog_open
    assert closed == []


def check_escape_quits_as_before_with_nothing_open():
    sim = _sim()
    closed = []
    sim.close = lambda: closed.append(1)
    _key(sim, ESC)
    assert closed == [1]


# ---------------------------------------------------------------- saving
def _confirm_save(sim, folder, name):
    dialog = sim.scene.dialog
    dialog.open_directory(folder)
    dialog.name_input.text = name
    dialog.confirm()


def check_save_selection_writes_partial_and_exits():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.force_manager_section.selection_rows[DRAG].dispatch("on_release")
    sim.control_section.scene_selection_panel.save_button.dispatch("on_release")
    _confirm_save(sim, folder, "part")
    scene = read_scene(os.path.join(folder, "part.pscene"))
    assert scene.kind == "partial"
    assert scene.order == ["a"]
    assert [f.type for f in scene.forces] == [DRAG]
    assert not sim.scene.is_editing
    assert not sim.engine.is_paused()
    assert not sim.scene.dialog_open
    assert sim.viewport_section.message_label.text == "Saved part.pscene: 1 entity, 1 force."


def check_save_full_writes_all_without_pausing():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.simulation_time = 2.5
    sim.control_section.scene_controls.save_full_button.dispatch("on_release")
    assert not sim.engine.is_paused()
    _confirm_save(sim, folder, "whole")
    scene = read_scene(os.path.join(folder, "whole.pscene"))
    assert scene.kind == "full"
    assert sorted(scene.order) == ["a", "b", "c", "r"]
    assert len(scene.forces) == 2
    assert scene.sim_time == 2.5
    assert not sim.engine.is_paused()
    assert sim.viewport_section.message_label.text == "Saved whole.pscene: 4 entities, 2 forces."


def check_full_save_captures_state_at_confirm():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.scene.request_save_full()
    sim.engine.step(0.5)
    position = sim.engine.get_render_data()[0]["position"]
    _confirm_save(sim, folder, "later")
    scene = read_scene(os.path.join(folder, "later.pscene"))
    assert tuple(scene.groups["ball"]["position"][0]) == position


def check_failed_save_keeps_editor_and_selection():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.scene.request_save_selection()
    dialog = sim.scene.dialog
    dialog.name_input.text = "x"
    dialog.current_dir = os.path.join(tempfile.mkdtemp(), "gone")
    dialog.confirm()
    assert sim.scene.is_editing
    assert _ids(sim) == {"a"}
    assert sim.scene.dialog_open
    assert "Couldn't save" in dialog.message_label.text
    assert "Couldn't save" in sim.viewport_section.message_label.text


def check_cancelled_dialog_returns_to_editor():
    sim = _sim()
    sim.scene.enter_editor()
    _click_entity(sim, "a")
    sim.scene.request_save_selection()
    sim.scene.dialog.dismiss()
    assert not sim.scene.dialog_open
    assert sim.scene.is_editing
    assert _ids(sim) == {"a"}


def check_force_only_selection_can_be_saved():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.scene.enter_editor()
    sim.force_manager_section.selection_rows[DRAG].dispatch("on_release")
    sim.scene.request_save_selection()
    _confirm_save(sim, folder, "forces")
    scene = read_scene(os.path.join(folder, "forces.pscene"))
    assert scene.order == []
    assert len(scene.forces) == 1


def check_entity_only_selection_can_be_saved():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.scene.enter_editor()
    _click_entity(sim, "r")
    sim.scene.request_save_selection()
    _confirm_save(sim, folder, "rect")
    scene = read_scene(os.path.join(folder, "rect.pscene"))
    assert scene.order == ["r"]
    assert scene.forces == []


def check_last_folder_is_remembered():
    sim = _sim()
    folder = tempfile.mkdtemp()
    sim.scene.request_save_full()
    _confirm_save(sim, folder, "one")
    sim.scene.request_save_full()
    assert sim.scene.dialog.current_dir == folder
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
