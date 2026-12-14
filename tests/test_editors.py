"""Input fields, the Force Manager and the Entity Editor."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
from kivy.uix.textinput import TextInput

from physics_sim import Ball, CircleObstacle, NumpyPhysicsEngine, RectangleObstacle, SimulationConfig, Simulator
from physics_sim.forces import CentralGravityForce, DragForce, ExplosionImpulseForce, LinearGravityForce, get_supported_forces
from physics_sim.ui.parameter_fields import ParameterFields

SPACE, KEY_A, TAB = 32, 97, 9


# ---------------------------------------------------------------- fields
def _fields(refuse=None):
    calls = []

    def change(name, value):
        if refuse:
            raise ValueError(refuse)
        calls.append((name, value))

    fields = ParameterFields({
        "mass": {"type": "float", "default": 1.23456, "min": 0.1, "max": 100.0, "label": "Mass (kg)"},
        "count": {"type": "int", "default": 3, "min": 1, "max": 9, "label": "Count"},
        "place": {"type": "vector", "default": [1.23456, 2.0, -3.0], "label": "Place [x, y, z]"},
        "color": {"type": "color", "default": (10, 20, 30), "label": "Color"},
        "fast": {"type": "bool", "default": False, "label": "Fast"},
        "tiny": {"type": "float", "default": 1e-06, "label": "Tiny"},
    }, change)
    return fields, calls


def _type(fields, name, text, i=0):
    fields.fields[name].inputs[i].text = text
    fields.fields[name].inputs[i].dispatch("on_text_validate")


def _shown(fields, name):
    return [box.text for box in fields.fields[name].inputs]


def check_fields_show_values():
    fields, calls = _fields()
    assert _shown(fields, "mass") == ["1.23"] and _shown(fields, "count") == ["3"]
    assert _shown(fields, "place") == ["1.23", "2.00", "-3.00"] and _shown(fields, "color") == ["10", "20", "30"]
    assert _shown(fields, "tiny") == ["1e-06"]
    assert fields.fields["place"].label == "Place" and fields.fields["mass"].label == "Mass (kg)"
    fields.commit()
    assert calls == []


def check_only_the_changed_number_is_applied():
    fields, calls = _fields()
    _type(fields, "place", "5", 1)
    assert calls == [("place", [1.23456, 5.0, -3.0])]
    assert _shown(fields, "place") == ["1.23", "5.00", "-3.00"]
    _type(fields, "color", "40", 2)
    assert calls[-1] == ("color", (10, 20, 40))
    _type(fields, "count", "4.0")
    assert calls[-1] == ("count", 4) and type(calls[-1][1]) is int
    fields.fields["fast"].checkbox.active = True
    assert calls[-1] == ("fast", True) and len(calls) == 4


def check_leaving_a_field_applies_it_once():
    fields, calls = _fields()
    box = fields.fields["mass"].inputs[0]
    box.focus = True
    box.text = "7"
    assert calls == []
    box.focus = False
    assert calls == [("mass", 7.0)]
    fields.commit()
    assert calls == [("mass", 7.0)]


def check_limits():
    fields, calls = _fields()
    _type(fields, "mass", "500")
    assert calls == [("mass", 100.0)] and _shown(fields, "mass") == ["100.00"]
    assert fields.message_label.text == "Mass (kg) has to be between 0.1 and 100, so it is 100 now."
    _type(fields, "color", "-5")
    assert calls[-1] == ("color", (0, 20, 30))
    _type(fields, "mass", "5")
    assert fields.message_label.text == ""


def check_what_is_not_a_number():
    for text in ("abc", "", "nan", "inf", "1,5"):
        fields, calls = _fields()
        box = fields.fields["mass"].inputs[0]
        normal = list(box.background_color)
        _type(fields, "mass", text)
        assert calls == [] and fields.fields["mass"].value == 1.23456, text
        assert fields.message_label.text == "Mass (kg) needs a number. The old value is still used."
        assert box.text == text and list(box.background_color) != normal
        _type(fields, "mass", "2")
        assert calls == [("mass", 2.0)] and list(box.background_color) == normal and fields.message_label.text == ""


def check_refused_values():
    fields, calls = _fields(refuse="That can't be.")
    _type(fields, "mass", "5")
    fields.fields["fast"].checkbox.active = True
    assert fields.message_label.text == "That can't be."
    assert fields.fields["mass"].value == 1.23456 and fields.fields["fast"].checkbox.active is False


def check_closed_fields_do_nothing():
    fields, calls = _fields()
    fields.fields["mass"].inputs[0].text = "5"
    fields.close()
    fields.commit()
    fields.fields["mass"].inputs[0].dispatch("on_text_validate")
    assert calls == []


def check_no_room_for_an_empty_message():
    fields, _ = _fields()
    assert fields.message_label.height == 0
    _type(fields, "mass", "abc")
    assert fields.message_label.height > 0
    _type(fields, "mass", "3")
    assert fields.message_label.height == 0


# ---------------------------------------------------------------- app
def _sim(dims=2):
    cfg = SimulationConfig(screen_width=1200, screen_height=800, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0, 6.0)[:dims]))
    sim.setup()
    sim.engine.add_entity(Ball(np.array([2.123456, 3.0, 3.0])[:dims], np.array([0.5, 0.0, 0.0])[:dims], entity_id="a", radius=0.3))
    sim.engine.add_entity(Ball(np.array([8.0, 3.0, 3.0])[:dims], np.zeros(dims), entity_id="b", radius=0.3))
    return sim


def _editor(sim):
    return sim.control_section.entity_editor


def _click(sim, place):
    x, y = sim.viewport_section.renderer.viewport.to_screen(np.array(place, dtype=float))
    sim.on_mouse_press(x, y, "left", [])


def _click_ball(sim, name):
    _click(sim, sim.engine.get_entity_for_editing(name).position)


def _box(sim, name, i=0):
    return _editor(sim).fields.fields[name].inputs[i]


def _ball(sim, name="a"):
    return sim.engine.get_entity_for_editing(name)


def check_clicking_while_running_pauses():
    for dims in (2, 3):
        sim = _sim(dims)
        sim.on_update(1 / 60)
        _click_ball(sim, "a")
        assert sim.engine.is_paused() and sim.control_section.speed_controls.is_paused
        assert _editor(sim).mode == "edit" and _editor(sim).entity_instance.id == "a"
        assert sim.viewport_section.renderer.is_paused()
        sim.on_key_press("space")
        assert not sim.engine.is_paused() and _editor(sim).mode == "idle"


def check_clicking_nothing_does_not_pause():
    sim = _sim()
    _click(sim, (5.0, 7.0))
    assert not sim.engine.is_paused() and _editor(sim).mode == "idle"


def check_values_apply_without_saving():
    sim = _sim()
    _click_ball(sim, "a")
    _box(sim, "mass").text = "7"
    _box(sim, "mass").dispatch("on_text_validate")
    assert _ball(sim).mass == 7.0 and sim.engine.get_inventory_data()[0]["mass"] == 7.0
    assert _ball(sim).position[0] == 2.123456
    assert not hasattr(_editor(sim), "save_button")


def check_groups():
    expected = {
        2: {"Body": ["radius", "mass", "restitution", "friction_coefficient", "drag_coefficient"],
            "Motion": ["position", "velocity", "enable_rotation"], "Look": ["color"]},
    }
    expected[3] = expected[2]
    for dims in (2, 3):
        sim = _sim(dims)
        _click_ball(sim, "a")
        editor = _editor(sim)
        assert list(editor.group_buttons) == ["Body", "Motion", "Look"]
        for group, names in expected[dims].items():
            editor.group_buttons[group].dispatch("on_release")
            assert list(editor.fields.fields) == names, (dims, group)
        editor.group_buttons["Motion"].dispatch("on_release")
        editor.fields.fields["enable_rotation"].checkbox.active = True
        assert list(editor.fields.fields) == ["position", "velocity", "enable_rotation", "angular_velocity", "orientation"]
        assert _ball(sim).enable_rotation


def check_obstacles_have_their_position_in_body():
    sim = _sim()
    sim.engine.add_entity(RectangleObstacle(position=np.array([5.0, 6.0]), width=2.0, height=1.0, entity_id="box"))
    _click(sim, (5.0, 6.0))
    assert list(_editor(sim).group_buttons) == ["Body", "Look"]
    assert list(_editor(sim).fields.fields) == ["position", "width", "height", "friction_coefficient"]


def check_typed_value_applies_when_the_next_click_closes_the_field():
    nexts = {
        "group": lambda sim: _editor(sim).group_buttons["Look"].dispatch("on_release"),
        "other ball": lambda sim: _click_ball(sim, "b"),
        "empty place": lambda sim: _click(sim, (5.0, 7.0)),
        "close": lambda sim: _editor(sim).close_button.dispatch("on_release"),
        "running": lambda sim: sim.control_section.speed_controls.pause_button.dispatch("on_release"),
        "adding": lambda sim: sim.control_section.placement_controls.type_buttons["Ball"].dispatch("on_release"),
        "selecting": lambda sim: sim.scene.enter_editor(),
    }
    for name, click in nexts.items():
        sim = _sim()
        _click_ball(sim, "a")
        box = _box(sim, "mass")
        box.focus = True
        box.text = "9"
        click(sim)  # Kivy takes the focus away after the click was handled
        box.focus = False
        assert _ball(sim).mass == 9.0 and _ball(sim, "b").mass == 1.0, name


def check_delete_and_close():
    sim = _sim()
    _click_ball(sim, "a")
    _box(sim, "mass").text = "9"
    _editor(sim).delete_button.dispatch("on_release")
    assert [d["id"] for d in sim.engine.get_render_data()] == ["b"] and _editor(sim).mode == "idle"
    _click_ball(sim, "b")
    _editor(sim).close_button.dispatch("on_release")
    assert _editor(sim).mode == "idle" and sim.entity_selector.get_selected_entity() is None
    assert sim.engine.is_paused()


# ---------------------------------------------------------------- adding
def _types(sim):
    return sim.control_section.placement_controls.type_buttons


def check_type_buttons():
    sim = _sim()
    buttons = _types(sim)
    assert [b.text for b in buttons.values()] == ["+ Ball", "+ Rectangle", "+ Circle"]
    buttons["Rectangle"].dispatch("on_release")
    assert sim.add_mode and _editor(sim).entity_class is RectangleObstacle
    buttons["Circle"].dispatch("on_release")
    assert sim.add_mode and _editor(sim).entity_class is CircleObstacle
    buttons["Circle"].dispatch("on_release")
    assert not sim.add_mode and _editor(sim).mode == "idle"
    sim.on_key_press("a")
    assert sim.add_mode and _editor(sim).entity_class is CircleObstacle
    sim.on_key_press("tab")
    assert sim.add_mode and _editor(sim).entity_class is Ball
    _editor(sim).close_button.dispatch("on_release")
    assert not sim.add_mode and _editor(sim).mode == "idle"


def check_typed_values_are_used_for_new_entities():
    for dims in (2, 3):
        sim = _sim(dims)
        _types(sim)["Ball"].dispatch("on_release")
        _box(sim, "mass").text = "4"
        _editor(sim).group_buttons["Motion"].dispatch("on_release")
        assert "position" not in _editor(sim).fields.fields
        _box(sim, "velocity", 1).text = "-2"
        _click(sim, (5.0, 6.0, 3.0)[:dims])
        new = [_ball(sim, d["id"]) for d in sim.engine.get_render_data() if d["id"] not in ("a", "b")]
        assert len(new) == 1 and new[0].mass == 4.0 and new[0].velocity[1] == -2.0 and len(new[0].velocity) == dims
        _types(sim)["Rectangle"].dispatch("on_release")
        _types(sim)["Ball"].dispatch("on_release")
        _editor(sim).group_buttons["Body"].dispatch("on_release")
        assert _box(sim, "mass").text == "4.00"
        sim.toggle_dimensions()
        sim.toggle_dimensions()
        assert _editor(sim).get_parameters()["mass"] == 1.0


# ---------------------------------------------------------------- forces
def _active(sim, kind):
    return [f for f in sim.engine.get_forces() if type(f) is kind]


def check_all_forces_are_listed_with_switches():
    sim = _sim()
    manager = sim.force_manager_section
    names = [f.get_name() for f in get_supported_forces()]
    assert list(manager.switches) == names and list(manager.name_buttons) == names
    assert [b.text for b in manager.name_buttons.values()] == [
        "Central Gravity", "Linear Gravity", "Drag", "Vortex", "Wire", "Spring Tether", "Explosion", "Pairwise Distance",
    ]
    assert all(f.get_description() for f in get_supported_forces())
    for name in names:
        manager.switches[name].dispatch("on_release")
        assert manager.switches[name].text == "ON" and manager.chosen.get_name() == name
    assert len(sim.engine.get_forces()) == 8
    sim.on_update(1 / 60)
    for name in names:
        manager.switches[name].dispatch("on_release")
        assert manager.switches[name].text == "OFF"
    assert sim.engine.get_forces() == []


def check_force_values_apply_at_once():
    sim = _sim()
    manager = sim.force_manager_section
    manager.switches["CentralGravity"].dispatch("on_release")
    box = manager.fields.fields["center_mass"].inputs[0]
    box.text = "30"
    box.dispatch("on_text_validate")
    force = _active(sim, CentralGravityForce)[0]
    assert force.center_mass == 30.0 and np.allclose(force.center, (6.0, 4.0))


def check_values_of_a_force_that_is_off():
    for dims in (2, 3):
        sim = _sim(dims)
        manager = sim.force_manager_section
        manager.name_buttons["CentralGravity"].dispatch("on_release")
        assert sim.engine.get_forces() == []
        box = manager.fields.fields["center_mass"].inputs[0]
        box.focus = True
        box.text = "30"
        manager.switches["CentralGravity"].dispatch("on_release")  # before the focus is lost
        box.focus = False
        assert _active(sim, CentralGravityForce)[0].center_mass == 30.0
        assert len(_active(sim, CentralGravityForce)[0].center) == dims
        manager.switches["CentralGravity"].dispatch("on_release")
        manager.switches["CentralGravity"].dispatch("on_release")
        assert _active(sim, CentralGravityForce)[0].center_mass == 30.0
        sim.toggle_dimensions()
        manager.switches["CentralGravity"].dispatch("on_release")
        force = _active(sim, CentralGravityForce)[0]
        assert force.center_mass == 2.0 and len(force.center) == 5 - dims


def check_gravity_points_down_in_both_dimensions():
    for dims in (2, 3):
        sim = _sim(dims)
        manager = sim.force_manager_section
        manager.name_buttons["LinearGravityForce"].dispatch("on_release")
        assert [b.text for b in manager.fields.fields["acceleration"].inputs] == ["0.00"] * (dims - 1) + ["-9.81"]


def check_explosion_goes_off_again():
    sim = _sim()
    switch = sim.force_manager_section.switches["Explosion"]
    for _ in range(2):
        sim.force_manager_section.switches["Explosion"].dispatch("on_release")
        assert _active(sim, ExplosionImpulseForce)[0].get_runtime_state()["time"] == 0.0
        for _ in range(60):
            sim.on_update(1 / 60)
        assert _active(sim, ExplosionImpulseForce)[0].get_runtime_state()["time"] > 0.0
        sim.force_manager_section.switches["Explosion"].dispatch("on_release")


def check_typing_survives_the_periodic_refresh():
    sim = _sim()
    manager = sim.force_manager_section
    manager.switches["Drag"].dispatch("on_release")
    box = manager.fields.fields["fluid_density"].inputs[0]
    box.text = "3"
    sim.on_update(100.0)
    assert manager.fields.fields["fluid_density"].inputs[0] is box and box.text == "3"


def check_switching_to_another_force_applies_what_was_typed():
    sim = _sim()
    manager = sim.force_manager_section
    manager.switches["Drag"].dispatch("on_release")
    manager.fields.fields["fluid_density"].inputs[0].text = "3"
    manager.name_buttons["Vortex"].dispatch("on_release")
    assert _active(sim, DragForce)[0].fluid_density == 3.0 and manager.chosen.get_name() == "Vortex"


def check_everything_fits():
    from kivy.base import EventLoop
    for dims in (2, 3):
        sim = _sim(dims)
        manager = sim.force_manager_section
        manager.size_hint = (None, None)
        manager.size = (1058 * SCALE, 200 * SCALE)
        for force in get_supported_forces():
            manager.name_buttons[force.get_name()].dispatch("on_release")
            for _ in range(5):
                EventLoop.idle()
                manager.do_layout()
            for scroll in (manager.list_scroll, manager.editor_scroll):
                assert 0 < scroll.content.height <= scroll.height, (dims, force, scroll.content.height, scroll.height)
""".replace("SPACE, KEY_A, TAB = 32, 97, 9", "from kivy.metrics import dp\nSCALE = dp(1)")


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
