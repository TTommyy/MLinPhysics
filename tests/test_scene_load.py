"""Loading full and partial scenes through Simulator."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import os
import tempfile

import numpy as np

from physics_sim import (
    Ball,
    DragForce,
    ExplosionImpulseForce,
    LinearGravityForce,
    NumpyPhysicsEngine,
    SimulationConfig,
    Simulator,
    VortexForce,
)
from physics_sim.scene.codec import write_scene

DRAG = DragForce.get_name()


def _sim(dims=2):
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0, 6.0)[:dims]))
    sim.setup()
    sim.engine.add_entity(_ball(dims, "old", 2.0))
    sim.engine.add_force(LinearGravityForce())
    sim.force_manager_section.update_active_forces(sim.engine.get_forces())
    sim._refresh_inventory()
    return sim


def _ball(dims, entity_id, x):
    return Ball(
        np.array([x, 3.0, 3.0][:dims]), np.array([1.0, 0.0, 0.0][:dims]), entity_id=entity_id
    )


def _file(kind, dims=2, bounds=None, names=("n1", "n2"), forces=(), sim_time=0.0, x=4.0, bvh=True, friction=True):
    engine = NumpyPhysicsEngine(
        bounds=bounds or (12.0, 8.0, 6.0)[:dims], bvh=bvh, friction_enabled=friction
    )
    for i, name in enumerate(names):
        engine.add_entity(_ball(dims, name, x + i))
    for force in forces:
        engine.add_force(force)
    scene = engine.export_scene(kind=kind, sim_time=sim_time)
    path = os.path.join(tempfile.mkdtemp(), f"{kind}.pscene")
    write_scene(path, scene)
    return path


def _ids(sim):
    return sorted(d["id"] for d in sim.engine.get_render_data())


def _load(sim, path):
    sim.scene.request_load()
    dialog = sim.scene.dialog
    dialog.open_directory(os.path.dirname(path))
    dialog.select_file(path)
    dialog.confirm()
    return dialog


def check_load_button_opens_dialog():
    sim = _sim()
    sim.control_section.scene_controls.load_button.dispatch("on_release")
    assert sim.scene.dialog_open
    assert sim.scene.dialog.popup.title == "Load Scene"


def check_full_load_replaces_everything():
    sim = _sim()
    sim.energy_manager_section.add_energy_sample(ke=1.0, pe=1.0, total=2.0, time=0.5)
    path = _file("full", forces=[DragForce()], sim_time=7.5)
    dialog = _load(sim, path)
    assert _ids(sim) == ["n1", "n2"]
    assert [type(f) for f in sim.engine.get_forces()] == [DragForce]
    assert sim._simulation_time == 7.5
    assert not dialog.is_open
    assert sim.viewport_section.message_label.text == "Loaded full.pscene. Scene replaced. Paused."


def check_full_load_clears_energy_history():
    sim = _sim()
    calls = []
    original = sim.energy_manager_section.clear_history
    sim.energy_manager_section.clear_history = lambda: (calls.append(1), original())
    _load(sim, _file("full"))
    assert calls == [1]


def check_full_load_adopts_other_bounds():
    sim = _sim()
    _load(sim, _file("full", bounds=(30.0, 10.0), x=25.0))
    renderer = sim.viewport_section.renderer
    assert sim.engine.bounds == (30.0, 10.0)
    assert (renderer.sim_width, renderer.sim_height) == (30.0, 10.0)
    assert sim.engine.get_render_data()[0]["position"][0] == 25.0
    assert renderer.scale == min(renderer.region.width / 30.0, renderer.region.height / 10.0)


def check_bounds_survive_later_dimension_toggle():
    sim = _sim()
    _load(sim, _file("full", bounds=(30.0, 10.0)))
    sim.toggle_dimensions()
    sim.toggle_dimensions()
    assert sim.engine.bounds == (30.0, 10.0)


def check_full_load_switches_dimensions():
    sim = _sim()
    _load(sim, _file("full", dims=3, bounds=(14.0, 9.0, 7.0)))
    assert sim.engine.dimensions == 3
    assert sim.engine.bounds == (14.0, 9.0, 7.0)
    assert sim.viewport_section.renderer.dimensions == 3
    assert "3D" in sim.control_section.display_controls.dimension_button.text
    sim.on_update(1.0 / 60.0)


def check_full_load_restores_engine_settings():
    sim = _sim()
    _load(sim, _file("full", bvh=False, friction=False))
    assert sim.engine._bvh_enabled is False
    assert sim.engine.friction_enabled is False


def check_full_load_clears_entity_editor():
    sim = _sim()
    sim.pause()
    sim._load_entity_into_editor("old")
    assert sim.control_section.entity_editor.entity_instance is not None
    _load(sim, _file("full"))
    assert sim.control_section.entity_editor.entity_instance is None


def check_full_load_turns_off_add_mode():
    sim = _sim()
    sim.control_section.placement_controls.set_add_mode(True)
    sim._on_add_mode_toggle(True)
    _load(sim, _file("full"))
    assert sim.add_mode is False
    assert sim.control_section.placement_controls.add_mode is False


def check_merge_keeps_time_and_existing_state():
    sim = _sim()
    sim._simulation_time = 3.0
    engine = sim.engine
    _load(sim, _file("partial", sim_time=99.0))
    assert sim.engine is engine
    assert _ids(sim) == ["n1", "n2", "old"]
    assert sim._simulation_time == 3.0
    assert sim.engine.bounds == (12.0, 8.0)


def check_merge_message_reports_results():
    sim = _sim()
    sim.engine.add_force(VortexForce(center=(1.0, 1.0)))
    # "old" clashes with the running scene; "far" is outside its bounds.
    engine = NumpyPhysicsEngine(bounds=(40.0, 8.0))
    engine.add_entity(_ball(2, "old", 2.0))
    engine.add_entity(_ball(2, "far", 30.0))
    engine.add_force(VortexForce(center=(1.0, 1.0)))
    engine.add_force(ExplosionImpulseForce(center=(1.0, 1.0)))
    path = os.path.join(tempfile.mkdtemp(), "partial.pscene")
    write_scene(path, engine.export_scene(kind="partial"))
    _load(sim, path)
    assert sim.viewport_section.message_label.text == (
        "Merged partial.pscene: 1 added, 1 skipped (out of bounds), 1 ID reassigned, "
        "Vortex replaced, Explosion added. Paused."
    )


def check_merge_message_omits_empty_parts():
    sim = _sim()
    _load(sim, _file("partial", names=("n1",)))
    assert sim.viewport_section.message_label.text == "Merged partial.pscene: 1 added. Paused."


def check_merge_mismatch_keeps_dialog_open():
    sim = _sim()
    before = sim.engine.get_render_data()
    dialog = _load(sim, _file("partial", dims=3))
    assert dialog.is_open
    assert dialog.message_label.text == (
        "Can't merge: partial.pscene is 3D and the current scene is 2D. Nothing was changed."
    )
    assert sim.engine.get_render_data() == before
    assert not sim.engine.is_paused()


def check_any_load_leaves_sim_paused():
    for kind in ("full", "partial"):
        sim = _sim()
        _load(sim, _file(kind))
        assert sim.engine.is_paused()
        assert sim.viewport_section.renderer.is_paused()
        assert sim.control_section.display_controls.is_paused


def check_load_while_paused_stays_paused_in_sync():
    sim = _sim()
    sim.pause()
    _load(sim, _file("full"))
    assert sim.engine.is_paused()
    assert sim.viewport_section.renderer.is_paused()
    assert sim.control_section.display_controls.is_paused


def check_corrupt_file_changes_nothing():
    sim = _sim()
    engine = sim.engine
    path = os.path.join(tempfile.mkdtemp(), "bad.pscene")
    with open(path, "wb") as handle:
        handle.write(b"nope")
    dialog = _load(sim, path)
    assert sim.engine is engine
    assert _ids(sim) == ["old"]
    assert dialog.is_open
    assert "isn't a valid scene file" in dialog.message_label.text
    assert not sim.engine.is_paused()


def check_invalid_entities_change_nothing():
    sim = _sim()
    engine = sim.engine
    scene = NumpyPhysicsEngine(bounds=(12.0, 8.0))
    scene.add_entity(_ball(2, "x", 4.0))
    data = scene.export_scene()
    data.groups["ball"]["radius"][0] = -1.0
    path = os.path.join(tempfile.mkdtemp(), "bad.pscene")
    write_scene(path, data)
    for kind in ("full", "partial"):
        data.kind = kind
        write_scene(path, data)
        dialog = _load(sim, path)
        assert dialog.is_open
        assert sim.engine is engine
        assert _ids(sim) == ["old"]


def check_force_manager_and_inventory_refresh():
    sim = _sim()
    _load(sim, _file("full", forces=[DragForce()]))
    active = sim.force_manager_section._active_forces
    assert list(active) == [DRAG]
    assert sim.inventory_section.summary_label.text == "Entities: 2"


def check_app_keeps_running_after_load():
    sim = _sim()
    _load(sim, _file("full", forces=[LinearGravityForce()]))
    before = sim.engine.get_render_data()[0]["position"]
    sim.pause()
    sim.on_update(1.0 / 60.0)
    sim.on_update(1.0 / 60.0)
    assert sim.engine.get_render_data()[0]["position"] != before


def check_last_folder_remembered_after_load():
    sim = _sim()
    path = _file("partial")
    _load(sim, path)
    sim.scene.request_load()
    assert sim.scene.dialog.current_dir == os.path.dirname(path)


def check_set_dimensions_still_clears_scene():
    sim = _sim()
    sim.set_dimensions(3)
    assert sim.engine.dimensions == 3
    assert sim.engine.get_render_data() == []
    assert sim.engine.get_forces() == []
    assert sim._simulation_time == 0.0
    assert sim.viewport_section.renderer.dimensions == 3


def check_round_trip_through_real_save_flow():
    sim = _sim()
    sim.engine.add_force(DragForce())
    folder = tempfile.mkdtemp()
    sim.scene.request_save_full()
    dialog = sim.scene.dialog
    dialog.open_directory(folder)
    dialog.name_input.text = "whole"
    dialog.confirm()
    saved = sim.engine.get_render_data()
    other = _sim()
    _load(other, os.path.join(folder, "whole.pscene"))
    assert other.engine.get_render_data() == saved
    assert len(other.engine.get_forces()) == 2
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
