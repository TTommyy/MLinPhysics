"""Author field, default folder, and records on every save and load."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import os
import tempfile
from pathlib import Path

import numpy as np

from physics_sim import (
    Ball,
    DragForce,
    NumpyPhysicsEngine,
    SimulationConfig,
    Simulator,
)
from physics_sim.paths import scenes_dir
from physics_sim.scene.codec import read_scene, write_scene


def _sim():
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0)))
    sim.setup()
    sim.engine.add_entity(Ball(np.array([2.0, 3.0]), np.array([1.0, 0.0]), entity_id="a"))
    sim.engine.add_force(DragForce())
    sim.force_manager_section.update_active_forces(sim.engine.get_forces())
    sim._refresh_inventory()
    return sim


def _save(sim, name="scene", author=None, folder=None):
    folder = folder or tempfile.mkdtemp()
    dialog = sim.scene.dialog
    dialog.open_directory(folder)
    dialog.name_input.text = name
    if author is not None:
        dialog.author_input.text = author
    dialog.confirm()
    return os.path.join(folder, f"{name}.pscene")


def _save_full(sim, **kwargs):
    sim.scene.request_save_full()
    return _save(sim, **kwargs)


def _load(sim, path):
    sim.scene.request_load()
    dialog = sim.scene.dialog
    dialog.open_directory(os.path.dirname(path))
    dialog.select_file(path)
    dialog.confirm()
    return dialog


def _partial_file(dims=2, author="Ann"):
    engine = NumpyPhysicsEngine(bounds=(12.0, 8.0, 6.0)[:dims])
    engine.add_entity(Ball(np.array([4.0, 3.0, 2.0][:dims]), np.zeros(dims), entity_id="n"))
    path = os.path.join(tempfile.mkdtemp(), "part.pscene")
    write_scene(path, engine.export_scene(kind="partial", author=author))
    return path


def check_author_field_only_when_saving():
    sim = _sim()
    sim.scene.request_save_full()
    assert sim.scene.dialog.author_input.parent is not None
    sim.scene.dialog.dismiss()
    sim.scene.request_load()
    assert sim.scene.dialog.author_input.parent is None


def check_author_saved_to_file():
    sim = _sim()
    path = _save_full(sim, author="John Doe")
    assert read_scene(path).author == "John Doe"


def check_blank_author_saved_empty():
    sim = _sim()
    path = _save_full(sim, author="   ")
    assert read_scene(path).author == ""
    assert sim.scene.records[0].author_line().startswith("[Saved] ")


def check_author_field_starts_with_default():
    sim = _sim()
    sim.scene.request_save_full()
    assert sim.scene.dialog.author_input.text == "author@mlinphysics.com"


def check_author_field_starts_with_env_value():
    os.environ["MLINPHYSICS_AUTHOR"] = "Env Person"
    try:
        sim = _sim()
        path = _save_full(sim)
        assert read_scene(path).author == "Env Person"
    finally:
        del os.environ["MLINPHYSICS_AUTHOR"]


def check_clearing_author_field_stays_cleared_this_session():
    sim = _sim()
    _save_full(sim, author="")
    sim.scene.request_save_full()
    assert sim.scene.dialog.author_input.text == ""


def check_author_remembered_for_session():
    sim = _sim()
    _save_full(sim, author="John Doe")
    sim.scene.request_save_full()
    assert sim.scene.dialog.author_input.text == "John Doe"


def check_author_not_remembered_after_failed_save():
    sim = _sim()
    sim.scene.request_save_full()
    dialog = sim.scene.dialog
    dialog.author_input.text = "Nope"
    dialog.name_input.text = "x"
    dialog.current_dir = os.path.join(tempfile.mkdtemp(), "gone")
    dialog.confirm()
    dialog.dismiss()
    sim.scene.request_save_full()
    assert sim.scene.dialog.author_input.text == "author@mlinphysics.com"


def check_save_adds_record():
    sim = _sim()
    _save_full(sim, name="mine", author="John Doe")
    assert len(sim.scene.records) == 1
    record = sim.scene.records[0]
    assert record.action == "saved"
    assert record.tag_line().startswith("[SAVED] mine ")
    assert record.contents_line() == "[+] [FULL SCENE] 1 entity, 1 force"
    assert record.author == "John Doe"


def check_partial_save_adds_record():
    sim = _sim()
    sim.scene.enter_editor()
    sim.scene.selection.toggle_entity("a")
    sim.scene.request_save_selection()
    _save(sim, name="picked")
    assert sim.scene.records[0].tag_line().startswith("[SAVED] picked ")
    assert sim.scene.records[0].contents_line() == "[+] [PARTIAL SCENE] 1 entity, 0 forces"


def check_full_load_adds_record():
    sim = _sim()
    path = _save_full(sim, name="whole", author="Ann")
    _load(sim, path)
    record = sim.scene.records[0]
    assert record.tag_line().startswith("[LOADED] whole ")
    assert record.author == "Ann"
    assert len(sim.scene.records) == 2


def check_partial_load_adds_record():
    sim = _sim()
    _load(sim, _partial_file())
    record = sim.scene.records[0]
    assert record.tag_line().startswith("[LOADED] part ")
    assert record.author == "Ann"
    assert record.contents_line() == "[+] [PARTIAL SCENE] 1 entity, 0 forces"


def check_partial_load_counts_come_from_file():
    sim = _sim()
    engine = NumpyPhysicsEngine(bounds=(40.0, 8.0))
    engine.add_entity(Ball(np.array([30.0, 3.0]), np.zeros(2), entity_id="far"))
    path = os.path.join(tempfile.mkdtemp(), "far.pscene")
    write_scene(path, engine.export_scene(kind="partial"))
    _load(sim, path)
    assert len(sim.engine.get_render_data()) == 1
    assert sim.scene.records[0].contents_line() == "[+] [PARTIAL SCENE] 1 entity, 0 forces"


def check_newest_first():
    sim = _sim()
    _save_full(sim, name="first")
    _save_full(sim, name="second")
    assert [r.name for r in sim.scene.records] == ["second", "first"]


def check_records_reach_scenes_view():
    sim = _sim()
    _save_full(sim, name="seen")
    sim.inventory_section.scenes_button.dispatch("on_release")
    assert sim.inventory_section.summary_label.text == "Records: 1"
    assert sim.inventory_section.card_widgets[0].tag_label.text.startswith("[SAVED] seen ")


def check_failed_save_adds_no_record():
    sim = _sim()
    sim.scene.request_save_full()
    dialog = sim.scene.dialog
    dialog.name_input.text = "x"
    dialog.current_dir = os.path.join(tempfile.mkdtemp(), "gone")
    dialog.confirm()
    assert sim.scene.records == []


def check_failed_load_adds_no_record():
    sim = _sim()
    path = os.path.join(tempfile.mkdtemp(), "bad.pscene")
    with open(path, "wb") as handle:
        handle.write(b"nope")
    _load(sim, path).dismiss()
    assert sim.scene.records == []
    _load(sim, _partial_file(dims=3)).dismiss()
    assert sim.scene.records == []


def check_view_does_not_switch_on_save():
    sim = _sim()
    _save_full(sim)
    assert sim.inventory_section.view == "entities"


def check_periodic_refresh_leaves_scenes_view():
    sim = _sim()
    _save_full(sim)
    inventory = sim.inventory_section
    inventory.set_view("scenes")
    before = list(inventory.card_widgets)
    sim.on_update(100.0)
    assert inventory.card_widgets == before


def check_save_from_scenes_view_after_selecting():
    sim = _sim()
    inventory = sim.inventory_section
    inventory.set_view("scenes")
    sim.scene.enter_editor()
    assert inventory.view == "entities"
    sim.scene.selection.toggle_entity("a")
    sim.scene.request_save_selection()
    _save(sim, name="picked")
    assert inventory.view == "scenes"
    assert inventory.card_widgets[0].tag_label.text.startswith("[SAVED] picked ")


def check_dialog_starts_in_scenes_dir():
    sim = _sim()
    sim.scene.request_save_full()
    assert sim.scene.dialog.current_dir == str(scenes_dir())
    assert scenes_dir().is_dir()


def check_load_starts_in_scenes_dir():
    sim = _sim()
    sim.scene.request_load()
    assert sim.scene.dialog.current_dir == str(scenes_dir())


def check_home_is_a_file_falls_back():
    folder = tempfile.mkdtemp()
    blocked = os.path.join(folder, "file")
    with open(blocked, "w") as handle:
        handle.write("x")
    previous = os.environ["MLINPHYSICS_HOME"]
    os.environ["MLINPHYSICS_HOME"] = blocked
    try:
        sim = _sim()
        sim.scene.request_save_full()
        dialog = sim.scene.dialog
        assert dialog.current_dir == str(Path.home())
        assert dialog.message_label.text == f"Can't create {os.path.join(blocked, 'scenes')}."
        path = _save(sim, name="ok", folder=folder)
        assert os.path.exists(path)
    finally:
        os.environ["MLINPHYSICS_HOME"] = previous


def check_other_folder_remembered():
    sim = _sim()
    folder = tempfile.mkdtemp()
    _save_full(sim, folder=folder)
    sim.scene.request_load()
    assert sim.scene.dialog.current_dir == folder
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
