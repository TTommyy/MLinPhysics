"""Hiding entities: the button, the E key, and when they are drawn anyway."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np

from physics_sim import Ball, NumpyPhysicsEngine, SimulationConfig, Simulator

KEY_E, KEY_A, SPACE = 101, 97, 32


def _sim():
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0)))
    sim.setup()
    sim.engine.add_entity(Ball(np.array([2.0, 3.0]), np.array([0.0, 0.0]), entity_id="a", radius=0.3))
    return sim


def _key(sim, code):
    return sim._on_window_key_down(None, code, 0, "", [])


def _is_drawn(sim):
    parts = sim.viewport_section.renderer.entities
    calls = []
    original_render, original_clear = parts.render, parts.clear
    parts.render = lambda *a, **k: calls.append("render")
    parts.clear = lambda *a, **k: calls.append("clear")
    try:
        sim.on_draw()
    finally:
        parts.render, parts.clear = original_render, original_clear
    assert len(calls) == 1, calls
    return calls[0] == "render"


def check_button_and_key():
    sim = _sim()
    renderer = sim.viewport_section.renderer
    display = sim.control_section.display_controls
    assert display.entities_button.text == "Entities: ON" and renderer.show_entities
    assert _key(sim, KEY_E) is True
    assert not renderer.show_entities
    assert display.entities_button.text == "Entities: OFF"
    display.entities_button.dispatch("on_release")
    assert renderer.show_entities
    assert display.entities_button.text == "Entities: ON"


def check_button_sits_between_forces_and_pause():
    sim = _sim()
    children = sim.control_section.display_controls.get_layout().children[::-1]
    display = sim.control_section.display_controls
    order = [children.index(b) for b in (display.forces_button, display.entities_button, display.pause_button)]
    assert order == sorted(order) and order[1] == order[0] + 1 and order[2] == order[1] + 1


def check_shown_while_adding_and_selecting():
    sim = _sim()
    _key(sim, KEY_E)
    assert not _is_drawn(sim)
    sim.control_section.placement_controls.set_add_mode(True)
    sim.set_add_mode(True)
    assert _is_drawn(sim)
    sim.control_section.placement_controls.set_add_mode(False)
    sim.set_add_mode(False)
    assert not _is_drawn(sim)
    sim.scene.enter_editor()
    assert _is_drawn(sim)
    sim.scene.exit_editor()
    assert not _is_drawn(sim)


def check_hidden_ball_can_be_clicked():
    sim = _sim()
    _key(sim, KEY_E)
    sim.pause()
    viewport = sim.viewport_section.renderer.viewport
    x, y = viewport.to_screen(np.array([2.0, 3.0]))
    sim.on_mouse_press(x, y, "left", [])
    assert sim.entity_selector.get_selected_entity() == "a"
    assert sim.control_section.entity_editor.get_entity_object(np.array([2.0, 3.0]), entity_id="z") is not None
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
