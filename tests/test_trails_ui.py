"""Trails in the app: recording, the controls, the Trail buttons and what is shown."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
import pytest
from kivy.uix.textinput import TextInput

from physics_sim import Ball, NumpyPhysicsEngine, RectangleObstacle, SimulationConfig, Simulator
from physics_sim.simulation.sim_clock import SimClock
from physics_sim.view_styles import ViewStyles

KEY_T, KEY_A = 116, 97
FRAME = 1 / 60


def _ball(name, x, dims=2, **kwargs):
    return Ball(
        np.array([x, 5.0, 3.0][:dims]), np.array([0.5, 0.0, 0.0][:dims]), entity_id=name, radius=0.3, **kwargs
    )


def _sim(dims=2, **config):
    config.setdefault("view", ViewStyles())
    cfg = SimulationConfig(
        screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0, **config
    )
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0, 6.0)[:dims]))
    # Slow computers must not drop steps
    sim.clock = SimClock(cfg.timestep, timer=lambda: 0.0)
    sim.setup()
    sim.engine.add_entity(_ball("a", 2.0, dims))
    sim.engine.add_entity(_ball("b", 8.0, dims))
    sim.engine.add_entity(
        RectangleObstacle(position=np.array([5.0, 1.0, 1.0][:dims]), width=1.0, height=1.0,
                          entity_id="box", **({"depth": 1.0} if dims == 3 else {}))
    )
    sim.refresh_inventory()
    return sim


def _run(sim, frames=1):
    for _ in range(frames):
        sim.on_update(FRAME)


def _key(sim, code):
    return sim._on_window_key_down(None, code, 0, "", [])


def _display(sim):
    return sim.control_section.display_controls


def _drawn(sim, draw=None):
    # What the trail renderer was told to show, or None if it was cleared
    part = sim.viewport_section.renderer.trails
    calls = []
    part.render = lambda viewport, trails: calls.append(trails)
    part.clear = lambda: calls.append(None)
    try:
        (draw or sim.on_draw)()
    finally:
        del part.render, part.clear
    assert len(calls) == 1, calls
    return calls[0]


def _trail_buttons(root):
    return [w for w in root.walk(restrict=True) if getattr(w, "text", "").startswith("Trail: ")]


def _card_buttons(sim):
    # One list per card, in the order of the inventory
    return [_trail_buttons(card) for card in sim.inventory_section.card_widgets]


def _card_texts(sim):
    return [[b.text for b in buttons] for buttons in _card_buttons(sim)]


def _editor_buttons(sim):
    return _trail_buttons(sim.control_section.entity_editor.get_layout())


def _click(sim, position):
    viewport = sim.viewport_section.renderer.viewport
    x, y = viewport.to_screen(np.array(position))[:2]
    sim.on_mouse_press(x, y, "left", [])


def _path(sim, ball_id):
    # Steps of recorded movement of a ball
    return sum(len(b.positions) - 1 for b in sim.trails.recorder.blocks() if ball_id in b.ids)


def check_recording_is_always_on():
    sim = _sim()
    first = sim.engine.get_ball_states().positions
    _run(sim, 100)
    assert _drawn(sim) is None
    _key(sim, KEY_T)
    shown = _drawn(sim)
    assert set(shown.colors) == {"a", "b"}
    assert shown.timestep == 1 / 60
    blocks = shown.history.blocks()
    assert sum(len(b.positions) - 1 for b in blocks) == 100
    assert np.allclose(blocks[0].positions[0], first)
    assert np.allclose(blocks[-1].positions[-1], sim.engine.get_ball_states().positions)


def check_memory_limit_comes_from_the_config():
    from physics_sim.trail_settings import TrailSettings

    sim = _sim(trails=TrailSettings(memory_mb=1))
    for i in range(300):
        sim.engine.add_entity(_ball(f"n{i}", 1.0 + i % 10))
    states = sim.engine.get_ball_states()
    for _ in range(1000):
        sim.trails.recorder.record(states, states)
    assert 500_000 < sim.trails.recorder.size() <= 1_000_000


def check_off_looks_at_nothing():
    sim = _sim()
    assert sim.trails.shown([object()], 5.0) is None


def check_nothing_chosen_shows_nothing():
    sim = _sim()
    _run(sim, 3)
    _key(sim, KEY_T)
    _key(sim, KEY_T)
    assert sim.trails.choice.mode == "chosen"
    assert _drawn(sim) is None


def check_key_and_button_go_through_the_modes():
    for press in (
        lambda sim: _key(sim, KEY_T),
        lambda sim: _display(sim).trails_button.dispatch("on_release"),
    ):
        sim = _sim()
        assert _display(sim).trails_button.text == "Trails: OFF"
        seen = []
        for _ in range(3):
            press(sim)
            seen.append((sim.trails.choice.mode, _display(sim).trails_button.text))
        assert seen == [("all", "Trails: ALL"), ("chosen", "Trails: CHOSEN"), ("off", "Trails: OFF")]


def check_key_is_handled_unless_typing():
    sim = _sim()
    assert _key(sim, KEY_T) is True
    _key(sim, KEY_A)
    box = next(w for w in sim.root_widget.walk(restrict=True) if isinstance(w, TextInput))
    box.focus = True
    assert _key(sim, KEY_T) is False
    assert sim.trails.choice.mode == "all"


def check_order_in_the_panel():
    sim = _sim()
    display = _display(sim)
    children = display.get_layout().children[::-1]
    expected = [
        display.entities_button, display.trails_button, display.trail_style_button,
        display.clear_trails_button, display.pause_button,
    ]
    start = children.index(display.entities_button)
    assert children[start : start + 5] == expected
    assert display.clear_trails_button.text == "Clear Trails"


def check_style_button():
    sim = _sim()
    button = _display(sim).trail_style_button
    renderer = sim.viewport_section.renderer
    seen = [(button.text, renderer.trails.get_name())]
    for _ in range(3):
        button.dispatch("on_release")
        seen.append((button.text, renderer.trails.get_name()))
    assert seen == [
        ("Trail style: LINE", "line"), ("Trail style: DOTS", "dots"),
        ("Trail style: FADE", "fade"), ("Trail style: LINE", "line"),
    ]


def check_start_style_comes_from_the_config():
    sim = _sim(view=ViewStyles(trails="dots"))
    assert _display(sim).trail_style_button.text == "Trail style: DOTS"
    _display(sim).trail_style_button.dispatch("on_release")
    assert sim.viewport_section.renderer.trails.get_name() == "fade"


def check_clear_trails():
    sim = _sim()
    _key(sim, KEY_T)
    _run(sim, 5)
    _display(sim).clear_trails_button.dispatch("on_release")
    assert sim.trails.recorder.blocks() == []
    assert sim.trails.choice.mode == "all"
    start = sim.engine.get_ball_states().positions
    _run(sim)
    (block,) = sim.trails.recorder.blocks()
    assert len(block.positions) == 2 and np.allclose(block.positions[0], start)
    sim.pause()
    _display(sim).clear_trails_button.dispatch("on_release")
    _run(sim)
    assert sim.trails.recorder.blocks() == []


def check_trail_button_on_cards():
    sim = _sim()
    assert _card_texts(sim) == [["Trail: OFF"], ["Trail: OFF"]]
    _card_buttons(sim)[0][0].dispatch("on_release")
    assert sim.trails.choice.mode == "chosen" and sim.trails.choice.chosen == {"a"}
    assert _display(sim).trails_button.text == "Trails: CHOSEN"
    assert _card_texts(sim) == [["Trail: ON"], ["Trail: OFF"]]
    _run(sim)
    assert set(_drawn(sim).colors) == {"a"}
    sim.refresh_inventory()
    assert _card_texts(sim) == [["Trail: ON"], ["Trail: OFF"]]
    obstacle = next(d for d in sim.engine.get_scene_inventory_data() if d["id"] == "box")
    sim.inventory_section.render_with_data([*sim.engine.get_inventory_data(), obstacle])
    assert _card_texts(sim) == [["Trail: ON"], ["Trail: OFF"], []]


def check_selecting_a_scene():
    sim = _sim()
    _run(sim, 3)
    sim.scene.enter_editor()
    assert _card_texts(sim) == [[], [], []]
    sim.inventory_section.render_with_data(sim.engine.get_inventory_data())
    assert _card_texts(sim) == [[], []]
    assert _key(sim, KEY_T) is True
    assert set(_drawn(sim).colors) == {"a", "b"}
    _display(sim).trail_style_button.dispatch("on_release")
    assert sim.viewport_section.renderer.trails.get_name() == "dots"
    display = _display(sim)
    assert not (display.trails_button.disabled or display.trail_style_button.disabled)
    display.clear_trails_button.dispatch("on_release")
    assert sim.trails.recorder.blocks() == []
    sim.scene.exit_editor()
    assert _card_texts(sim) == [["Trail: ON"], ["Trail: ON"]]


def check_a_pressed_card_button_is_not_replaced():
    sim = _sim()
    button = _card_buttons(sim)[0][0]
    button.state = "down"
    sim.refresh_inventory()
    assert _card_buttons(sim)[0][0] is button
    button.state = "normal"
    sim.refresh_inventory()
    assert _card_buttons(sim)[0][0] is not button


def check_trail_button_in_the_editor():
    for dims in (2, 3):
        sim = _sim(dims)
        assert _editor_buttons(sim) == []
        _key(sim, KEY_A)
        assert sim.control_section.entity_editor.mode == "add" and _editor_buttons(sim) == []
        _key(sim, KEY_A)
        sim.pause()
        _click(sim, sim.engine.get_ball_states().positions[0])
        editor = sim.control_section.entity_editor
        assert editor.mode == "edit"
        editor.editor_input_fields["mass"].text = "7"
        (button,) = _editor_buttons(sim)
        assert button.text == "Trail: OFF"
        button.dispatch("on_release")
        assert _editor_buttons(sim) == [button] and button.text == "Trail: ON"
        assert editor.editor_input_fields["mass"].text == "7"
        assert _card_texts(sim) == [["Trail: ON"], ["Trail: OFF"]]
        _card_buttons(sim)[0][0].dispatch("on_release")
        assert button.text == "Trail: OFF"
        _click(sim, [5.0, 1.0, 1.0][:dims])
        assert editor.entity_instance.id == "box" and _editor_buttons(sim) == []


def check_all_disables_the_trail_buttons():
    sim = _sim()
    _card_buttons(sim)[0][0].dispatch("on_release")
    sim.pause()
    _click(sim, sim.engine.get_ball_states().positions[1])

    def states():
        buttons = [*_card_buttons(sim)[0], *_card_buttons(sim)[1], *_editor_buttons(sim)]
        return [(b.text, b.disabled) for b in buttons]

    off, on = ("Trail: OFF", False), ("Trail: ON", False)
    assert states() == [on, off, off]
    _key(sim, KEY_T)
    assert sim.trails.choice.mode == "off"
    assert states() == [on, off, off]
    _key(sim, KEY_T)
    assert sim.trails.choice.mode == "all"
    assert states() == [("Trail: ON", True)] * 3
    sim.refresh_inventory()
    assert states() == [("Trail: ON", True)] * 3
    _key(sim, KEY_T)
    assert states() == [on, off, off]


def check_deleting_a_ball():
    sim = _sim()
    for buttons in _card_buttons(sim):
        buttons[0].dispatch("on_release")
    _run(sim, 5)
    sim.pause()
    _click(sim, sim.engine.get_ball_states().positions[0])
    sim.control_section.entity_editor.delete_button.dispatch("on_release")
    assert _path(sim, "a") == 0 and _path(sim, "b") == 5
    assert sim.trails.choice.chosen == {"b"}
    assert set(_drawn(sim).colors) == {"b"}
    sim.add_entity(_ball("a", 2.0))
    sim.pause()
    _run(sim, 2)
    steps = sim.trails.recorder.step - 5
    assert steps > 0
    assert _path(sim, "a") == steps and _path(sim, "b") == 5 + steps
    assert set(_drawn(sim).colors) == {"b"}


def check_switching_dimensions_and_clearing():
    for change in (
        lambda sim: sim.set_dimensions(3),
        lambda sim: sim.clear_entities(),
        lambda sim: sim.apply_scene_replace(sim.engine.export_scene(sim_time=0.0)),
    ):
        sim = _sim()
        _card_buttons(sim)[0][0].dispatch("on_release")
        _display(sim).trail_style_button.dispatch("on_release")
        _run(sim, 5)
        assert _path(sim, "a") == 5
        change(sim)
        assert sim.trails.recorder.blocks() == [] and sim.trails.choice.chosen == set()
        assert all(texts == ["Trail: OFF"] for texts in _card_texts(sim))
        assert sim.trails.choice.mode == "chosen"
        assert _display(sim).trails_button.text == "Trails: CHOSEN"
        assert sim.viewport_section.renderer.trails.get_name() == "dots"
        assert _display(sim).trail_style_button.text == "Trail style: DOTS"
        _run(sim, 2)


def check_reset_updates_the_buttons():
    sim = _sim()
    _card_buttons(sim)[0][0].dispatch("on_release")
    sim.trails.reset()
    assert _card_texts(sim) == [["Trail: OFF"], ["Trail: OFF"]]


def check_16x_records_every_step():
    sim = _sim()
    _key(sim, KEY_T)
    sim.set_speed(16.0)
    _run(sim)
    assert _path(sim, "a") == _path(sim, "b") == 16
    assert sim.viewport_section.renderer.trails.pieces_sent == 32


def check_shown_step():
    sim = _sim()
    _key(sim, KEY_T)
    assert _drawn(sim).step == 0
    sim.set_speed(1 / 4)
    _run(sim, 4)
    steps = [_drawn(sim).step]
    for _ in range(5):
        steps.append(_drawn(sim, lambda: _run(sim)).step)
    assert steps == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    assert sim.trails.recorder.step == 2
    sim.pause()
    assert _drawn(sim).step == 2
    assert _drawn(sim, lambda: _run(sim)).step == 2


def check_trails_end_at_the_drawn_ball():
    sim = _sim()
    _key(sim, KEY_T)
    sim.set_speed(1 / 16)
    _run(sim, 40)
    entities = []
    part = sim.viewport_section.renderer.entities
    part.render = lambda viewport, data, *rest: entities.extend(data)
    shown = _drawn(sim)
    (block,) = shown.history.blocks()
    row = shown.step - block.first_step
    whole = int(row)
    path = block.positions[:, block.ids.index("a")]
    end = path[whole] + (path[whole + 1] - path[whole]) * (row - whole)
    ball = next(d for d in entities if d["id"] == "a")
    assert 0 < row - whole < 1
    assert np.allclose(end, ball["position"], atol=1e-6)


def check_moving_the_camera_while_paused():
    sim = _sim(3)
    _key(sim, KEY_T)
    _run(sim, 3)
    sim.pause()
    shown = _drawn(sim, sim.viewport_section.on_camera_changed)
    assert set(shown.colors) == {"a", "b"} and shown.step == 3


def check_editing_a_color_changes_the_trail():
    sim = _sim()
    _key(sim, KEY_T)
    _run(sim, 3)
    sim.pause()
    before = _drawn(sim)
    sim.on_draw()
    sent = sim.viewport_section.renderer.trails.pieces_sent
    _click(sim, sim.engine.get_ball_states().positions[0])
    editor = sim.control_section.entity_editor
    editor.editor_color_fields["color"].text = "[0, 0, 255]"
    editor.save_button.dispatch("on_release")
    after = _drawn(sim)
    assert tuple(before.colors["a"]) == (255, 0, 0)
    assert tuple(after.colors["a"]) == (0, 0, 255)
    assert tuple(after.colors["b"]) == (255, 0, 0)
    sim.on_draw()
    assert sim.viewport_section.renderer.trails.pieces_sent == sent + 6
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
