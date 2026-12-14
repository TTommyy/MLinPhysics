"""Speed in the app: steps per frame, drawing between steps, slider, keys and status."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
import pytest
from kivy.uix.textinput import TextInput

from physics_sim import Ball, NumpyPhysicsEngine, SimulationConfig, Simulator

MINUS, EQUALS = 45, 61
FRAME = 1 / 60


def _sim(dims=2):
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
    bounds = (12.0, 8.0, 6.0)[:dims]
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=bounds))
    sim.setup()
    for name, x in (("a", 2.0), ("b", 8.0)):
        sim.engine.add_entity(
            Ball(np.array([x, 3.0, 3.0][:dims]), np.array([1.0, 0.0, 0.0][:dims]), entity_id=name, radius=0.3)
        )
    return sim


def _key(sim, code):
    return sim._on_window_key_down(None, code, 0, "", [])


def _drawn_x(sim, ball_id="a"):
    seen = []
    sim.viewport_section.render_with_data = lambda data, sampler, trails: seen.append(data)
    sim.on_draw()
    return next(d["position"][0] for d in seen[-1] if d["id"] == ball_id)


def _engine_x(sim, ball_id="a"):
    return next(d["position"][0] for d in sim.engine.get_render_data() if d["id"] == ball_id)


def check_one_step_per_frame_at_1x():
    sim = _sim()
    for _ in range(3):
        sim.on_update(FRAME)
    assert sim.simulation_time == pytest.approx(3 * sim._config.timestep)


def check_four_steps_per_frame_at_4x():
    sim = _sim()
    sim.set_speed(4.0)
    sim.on_update(FRAME)
    assert sim.simulation_time == pytest.approx(4 * sim._config.timestep)


def check_balls_are_drawn_between_steps():
    sim = _sim()
    sim.set_speed(1 / 4)
    for _ in range(4):
        sim.on_update(FRAME)
    step = sim._config.timestep * 1.0
    start = _drawn_x(sim)
    xs = []
    for _ in range(3):
        sim.on_update(FRAME)
        xs.append(_drawn_x(sim))
    assert [x - start for x in xs] == pytest.approx([step / 4, step / 2, step * 3 / 4], abs=1e-9)


def check_a_frame_without_a_step_keeps_both_states():
    sim = _sim()
    sim.set_speed(1 / 4)
    for _ in range(4):
        sim.on_update(FRAME)
    before, after = sim._before, sim._after
    sim.on_update(FRAME)
    assert sim._before is before and sim._after is after


def check_states_are_read_once_per_step():
    sim = _sim()
    sim.set_speed(4.0)
    reads = []
    original = sim.engine.get_ball_states
    sim.engine.get_ball_states = lambda: reads.append(1) or original()
    sim.on_update(FRAME)
    assert len(reads) == 5


def check_paused_shows_the_exact_state():
    sim = _sim()
    sim.set_speed(1 / 16)
    for _ in range(40):
        sim.on_update(FRAME)
    sim.pause()
    assert _drawn_x(sim) == _engine_x(sim)
    sim.on_update(FRAME)
    assert _drawn_x(sim) == _engine_x(sim)
    viewport = sim.viewport_section.renderer.viewport
    x, y = viewport.to_screen(np.array([_engine_x(sim), 3.0]))[:2]
    sim.on_mouse_press(x, y, "left", [])
    assert sim.entity_selector.get_selected_entity() == "a"


def check_moving_a_ball_while_paused():
    sim = _sim()
    sim.set_speed(1 / 16)
    for _ in range(40):
        sim.on_update(FRAME)
    sim.pause()
    ball = sim.engine.get_entity_for_editing("a")
    ball.position = np.array([5.0, 3.0])
    assert sim.engine.update_entity_from_object(ball)
    sim.pause()
    sim.on_update(FRAME)
    assert abs(_drawn_x(sim) - 5.0) < 0.05


def check_slider_label_and_status():
    sim = _sim()
    display = sim.control_section.display_controls
    status = sim.control_section.status_display
    assert display.speed_slider.min == 0 and display.speed_slider.max == 8 and display.speed_slider.step == 1
    display.speed_slider.value = 8
    assert sim.clock.speed == 16.0
    assert display.speed_label.text == "Speed: 16x"
    assert status.speed_label.text == "Speed: 16x"
    sim.pause()
    display.speed_slider.value = 0
    assert sim.clock.speed == 1 / 16
    assert display.speed_label.text == "Speed: 1/16x"
    assert status.speed_label.text == "Speed: 1/16x"
    assert sim.engine.is_paused()


def check_keys():
    sim = _sim()
    slider = sim.control_section.display_controls.speed_slider
    assert _key(sim, MINUS) is True
    assert sim.clock.speed == 0.5 and slider.value == 3
    sim.set_speed(16.0)
    _key(sim, EQUALS)
    assert sim.clock.speed == 16.0 and slider.value == 8
    sim.set_speed(1 / 16)
    _key(sim, MINUS)
    assert sim.clock.speed == 1 / 16
    sim.control_section.placement_controls.set_add_mode(True)
    sim.set_add_mode(True)
    box = next(w for w in sim.root_widget.walk(restrict=True) if isinstance(w, TextInput))
    box.focus = True
    assert _key(sim, EQUALS) is False
    assert sim.clock.speed == 1 / 16


def check_status_when_too_slow():
    sim = _sim()
    status = sim.control_section.status_display
    status.update_speed(16.0, 0.58)
    assert status.speed_label.text == "Speed: 9.3x of 16x"
    status.update_speed(16.0, 0.97)
    assert status.speed_label.text == "Speed: 16x"


def check_status_reads_the_clock_every_second():
    sim = _sim()
    sim.set_speed(16.0)
    sim._config.timestep = 1e-9
    sim.on_update(1.0)
    assert sim.control_section.status_display.speed_label.text.startswith("Speed: ")
    assert " of 16x" in sim.control_section.status_display.speed_label.text


def check_speed_survives():
    sim = _sim()
    sim.set_speed(4.0)
    scene = sim.engine.export_scene(sim_time=0.0)
    sim.apply_scene_replace(scene)
    assert sim.clock.speed == 4.0
    assert sim.control_section.display_controls.speed_slider.value == 6
    sim.set_dimensions(3)
    assert sim.clock.speed == 4.0
    assert sim.control_section.display_controls.speed_label.text == "Speed: 4x"


def check_replacing_the_engine_forgets_states():
    sim = _sim()
    sim.on_update(FRAME)
    assert sim._after is not None
    sim.set_dimensions(3)
    assert sim._before is None and sim._after is None
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
