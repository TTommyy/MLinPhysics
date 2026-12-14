"""Hiding entities: the button, the E key, and every mode."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import Ball, NumpyPhysicsEngine, SimulationConfig, Simulator

KEY_E, KEY_A, SPACE = 101, 97, 32


def _sim(dims=2):
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0, 6.0)[:dims]))
    sim.setup()
    sim.engine.add_entity(Ball(np.array([2.0, 3.0, 3.0])[:dims], np.zeros(dims), entity_id="a", radius=0.3))
    return sim


def _key(sim, code):
    return sim._on_window_key_down(None, code, 0, "", [])


def check_button_and_key():
    sim = _sim()
    renderer = sim.viewport_section.renderer
    display = sim.control_section.style_controls
    assert display.entities_button.text == "Entities: ON" and renderer.show_entities
    assert _key(sim, KEY_E) is True
    assert not renderer.show_entities
    assert display.entities_button.text == "Entities: OFF"
    display.entities_button.dispatch("on_release")
    assert renderer.show_entities
    assert display.entities_button.text == "Entities: ON"


def _entity_pixels(sim):
    sim.on_draw()
    layer = sim.viewport_section.renderer.layers.entities
    fbo = Fbo(size=(1000, 700), with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(layer)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8)
    fbo.remove(layer)
    return int((pixels != 255).sum())


def check_off_means_off_in_every_mode():
    modes = {
        "running": lambda sim: None,
        "paused": lambda sim: sim.pause(),
        "adding": lambda sim: sim.control_section.placement_controls.type_buttons["Ball"].dispatch("on_release"),
        "adding while paused": lambda sim: (sim.pause(), _key(sim, KEY_A)),
        "selecting a scene": lambda sim: sim.scene.enter_editor(),
    }
    for dims in (2, 3):
        for name, enter in modes.items():
            sim = _sim(dims)
            button = sim.control_section.style_controls.entities_button
            enter(sim)
            assert _entity_pixels(sim) > 0, (dims, name)
            button.dispatch("on_release")
            assert button.text == "Entities: OFF" and _entity_pixels(sim) == 0, (dims, name)
            sim.on_update(1 / 60)
            assert _entity_pixels(sim) == 0, (dims, name)
            button.dispatch("on_release")
            assert _entity_pixels(sim) > 0, (dims, name)
            # Also if it was off before
            sim = _sim(dims)
            _key(sim, KEY_E)
            enter(sim)
            assert _entity_pixels(sim) == 0, (dims, name)


def check_hidden_ball_can_be_clicked():
    sim = _sim()
    _key(sim, KEY_E)
    sim.pause()
    viewport = sim.viewport_section.renderer.viewport
    x, y = viewport.to_screen(np.array([2.0, 3.0]))
    sim.on_mouse_press(x, y, "left", [])
    assert sim.entity_selector.get_selected_entity() == "a"
    assert sim.control_section.entity_editor.entity_instance.id == "a"
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
