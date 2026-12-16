"""Saving trails in scene files and loading them again, through Simulator."""

import pytest
from scene_ui_support import check_names, run_checks

from physics_sim.scene.model import format_size

SCRIPT = r"""
import os
import tempfile

import numpy as np

from physics_sim import Ball, NumpyPhysicsEngine, RectangleObstacle, SimulationConfig, Simulator
from physics_sim.scene.codec import read_scene, write_scene
from physics_sim.simulation.sim_clock import SimClock

FRAME = 1 / 60
KEY_T = 116


def _ball(name, x, dims=2):
    return Ball(
        np.array([x, 5.0, 3.0][:dims]), np.array([0.5, 0.3, 0.2][:dims]), entity_id=name, radius=0.2
    )


def _sim(dims=2, balls=(("a", 2.0), ("b", 8.0)), width=12.0):
    cfg = SimulationConfig(
        screen_width=900, screen_height=650, sim_width=width, sim_height=8.0, sim_depth=6.0
    )
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(width, 8.0, 6.0)[:dims]))
    # Slow computers must not drop steps
    sim.clock = SimClock(cfg.timestep, timer=lambda: 0.0)
    sim.setup()
    for name, x in balls:
        sim.engine.add_entity(_ball(name, x, dims))
    sim.engine.add_entity(
        RectangleObstacle(position=np.array([5.0, 1.0, 1.0][:dims]), width=1.0, height=1.0,
                          entity_id="box", **({"depth": 1.0} if dims == 3 else {}))
    )
    sim.refresh_inventory()
    return sim


def _run(sim, frames=1):
    for _ in range(frames):
        sim.on_update(FRAME)


def _choose(sim, *names):
    for data, card in zip(sim.engine.get_inventory_data(), sim.inventory_section.card_widgets):
        if data["id"] in names:
            _trail_buttons(card)[0].dispatch("on_release")


def _trail_buttons(root):
    return [w for w in root.walk(restrict=True) if getattr(w, "text", "").startswith("Trail: ")]


def _card_texts(sim):
    return [b.text for card in sim.inventory_section.card_widgets for b in _trail_buttons(card)]


def _mode_text(sim):
    return sim.control_section.style_controls.trails_button.text


def _confirm_save(sim, trails):
    dialog = sim.scene.dialog
    if trails:
        dialog.trails_button.dispatch("on_release")
    folder = tempfile.mkdtemp()
    dialog.open_directory(folder)
    dialog.name_input.text = "scene"
    dialog.confirm()
    assert not dialog.is_open, dialog.message_label.text
    return os.path.join(folder, "scene.pscene")


def _save_full(sim, trails=True):
    sim.scene.request_save_full()
    return _confirm_save(sim, trails)


def _open_partial(sim, names):
    sim.scene.enter_editor()
    sim.scene.selection.add_entities(names)
    sim.scene.request_save_selection()


def _save_partial(sim, names, trails=True):
    _open_partial(sim, names)
    return _confirm_save(sim, trails)


def _load(sim, path):
    sim.scene.request_load()
    dialog = sim.scene.dialog
    dialog.open_directory(os.path.dirname(path))
    dialog.select_file(path)
    dialog.confirm()
    return dialog


def _path(sim, ball_id):
    # (step, positions) of every piece, with steps counted from the newest one
    recorder = sim.trails.recorder
    return [
        (block.first_step + row - recorder.step, *map(tuple, points[row : row + 2].tolist()))
        for block in recorder.blocks() if ball_id in block.ids
        for points in [block.positions[:, block.ids.index(ball_id)]]
        for row in range(len(points) - 1)
    ]


def _assert_connected(pieces):
    assert all(a[2] == b[1] and b[0] == a[0] + 1 for a, b in zip(pieces, pieces[1:]))


def _go_on(sim, steps):
    if sim.engine.is_paused():
        sim.pause()
    before = sim.trails.recorder.step
    while sim.trails.recorder.step < before + steps:
        _run(sim)


def check_full_round_trip():
    for dims in (2, 3):
        sim = _sim(dims)
        _choose(sim, "a")
        _run(sim, 300)
        steps = sim.trails.recorder.step
        saved = {name: _path(sim, name) for name in "ab"}
        assert len(saved["a"]) == len(saved["b"]) == steps > 256
        path = _save_full(sim)

        other = _sim(5 - dims, balls=[("x", 4.0), ("b", 6.0)])
        _choose(other, "b")
        _run(other, 40)
        other.trails.choice.mode = "all"
        assert not _load(other, path).is_open
        assert {name: _path(other, name) for name in "ab"} == saved
        assert _path(other, "x") == []
        assert other.trails.choice.chosen == {"a"} and other.trails.choice.mode == "chosen"
        assert _mode_text(other) == "Trails: CHOSEN"
        assert _card_texts(other) == ["Trail: ON", "Trail: OFF"]

        _go_on(other, 5)
        longer = _path(other, "a")
        assert len(longer) == steps + 5
        _assert_connected(longer)


def check_every_mode_is_restored():
    for presses, mode in enumerate(("off", "all", "chosen")):
        sim = _sim()
        _run(sim, 3)
        for _ in range(presses):
            sim._on_window_key_down(None, KEY_T, 0, "", [])
        assert sim.trails.choice.mode == mode
        path = _save_full(sim)
        other = _sim()
        other.trails.choice.mode = "chosen" if mode == "all" else "all"
        _load(other, path)
        assert other.trails.choice.mode == mode and _mode_text(other) == f"Trails: {mode.upper()}"


def check_off_by_default():
    sim = _sim()
    _choose(sim, "a")
    _run(sim, 5)
    assert read_scene(_save_full(sim)).trails is not None
    sim.scene.request_save_full()
    dialog = sim.scene.dialog
    assert dialog.include_trails is False
    assert dialog.trails_button.text.startswith("Include trails: OFF")
    path = _confirm_save(sim, trails=False)
    assert read_scene(path).trails is None
    with np.load(path) as data:
        assert not any(key.startswith("trails") for key in data.files)
    assert read_scene(_save_partial(sim, ["a"], trails=False)).trails is None


def check_button_turns_on_and_off():
    sim = _sim()
    _run(sim, 5)
    sim.scene.request_save_full()
    dialog = sim.scene.dialog
    seen = []
    for _ in range(2):
        dialog.trails_button.dispatch("on_release")
        seen.append((dialog.include_trails, dialog.trails_button.text))
    assert seen == [(True, "Include trails: ON (0.1 MB)"), (False, "Include trails: OFF (0.1 MB)")]
    assert read_scene(_confirm_save(sim, trails=False)).trails is None


def check_button_shows_the_size():
    sim = _sim(balls=[(f"b{i}", 1.0 + i / 10) for i in range(100)])
    for request in (sim.scene.request_save_full, lambda: _open_partial(sim, ["b1", "box"])):
        request()  # nothing recorded
        assert sim.scene.dialog.trails_button is None and not sim.scene.dialog.include_trails
        sim.scene.dialog.dismiss()
    sim.scene.exit_editor()
    states = sim.engine.get_ball_states()
    for _ in range(4999):
        sim.trails.recorder.record(states, states)
    # A row is repeated whenever a block is full: 5019 rows of 800 bytes
    def text():
        dialog = sim.scene.dialog
        assert dialog.trails_button.parent is dialog.author_input.parent
        widgets = dialog.author_input.parent.children[::-1]
        assert widgets.index(dialog.trails_button) == widgets.index(dialog.author_input) + 1
        dialog.dismiss()
        return dialog.trails_button.text

    sim.scene.request_save_full()
    assert text() == "Include trails: OFF (4 MB)"
    _open_partial(sim, [f"b{i}" for i in range(10)] + ["box"])
    assert text() == "Include trails: OFF (0.4 MB)"
    sim.scene.selection.clear()
    sim.scene.selection.add_entities(["box"])
    sim.scene.request_save_selection()
    assert sim.scene.dialog.trails_button is None
    sim.scene.dialog.dismiss()
    sim.scene.request_load()
    assert sim.scene.dialog.trails_button is None


def check_partial_only_has_selected_balls():
    for dims in (2, 3):
        sim = _sim(dims)
        _choose(sim, "a", "b")
        _run(sim, 10)
        expected = [p[1:] for p in _path(sim, "b")]
        trails = read_scene(_save_partial(sim, ["b", "box"])).trails
        assert trails.chosen == ["b"] and trails.mode is None
        (block,) = trails.blocks
        assert block.ids == ["b"] and block.steps_ago == len(expected)
        points = block.positions[:, 0].tolist()
        assert [(tuple(a), tuple(b)) for a, b in zip(points, points[1:])] == expected


def check_merge_into_a_running_scene():
    for dims in (2, 3):
        source = _sim(dims, balls=[("a", 3.0), ("new", 6.0), ("far", 30.0)], width=40.0)
        _choose(source, "a", "far")
        _run(source, 50)
        saved = {name: _path(source, name) for name in ("a", "new", "far")}
        path = _save_partial(source, ["a", "new", "far", "box"])

        sim = _sim(dims)
        _choose(sim, "b")
        _run(sim, 20)
        sim.trails.choice.mode = "off"
        own = {name: _path(sim, name) for name in "ab"}
        assert not _load(sim, path).is_open
        ids = sim.engine.get_ball_states().ids
        (renamed,) = set(ids) - {"a", "b", "new"}
        assert {name: _path(sim, name) for name in "ab"} == own
        assert _path(sim, renamed) == saved["a"] and _path(sim, "new") == saved["new"]
        assert _path(sim, "far") == []
        assert sim.trails.choice.chosen == {"b", renamed}
        assert sim.trails.choice.mode == "off" and _mode_text(sim) == "Trails: OFF"
        on = {i for i, text in zip(ids, _card_texts(sim)) if text == "Trail: ON"}
        assert on == {"b", renamed}

        lengths = {name: len(_path(sim, name)) for name in ids}
        _go_on(sim, 5)
        for name in ids:
            pieces = _path(sim, name)
            assert len(pieces) == lengths[name] + 5
            _assert_connected(pieces)


def check_merge_without_trails_keeps_everything():
    path = _save_partial(_sim(balls=[("n", 3.0)]), ["n"], trails=False)
    for mode in ("off", "all", "chosen"):
        sim = _sim()
        _choose(sim, "b")
        _run(sim, 20)
        sim.trails.choice.mode = mode
        own = {name: _path(sim, name) for name in "ab"}
        _load(sim, path)
        assert "n" in sim.engine.get_ball_states().ids
        assert {name: _path(sim, name) for name in "ab"} == own and len(own["a"]) == 20
        assert sim.trails.choice.chosen == {"b"} and sim.trails.choice.mode == mode


def check_full_scene_without_trails():
    path = _save_full(_sim(), trails=False)
    for mode in ("off", "all", "chosen"):
        sim = _sim()
        _choose(sim, "a")
        _run(sim, 5)
        sim.trails.choice.mode = mode
        _load(sim, path)
        assert sim.trails.recorder.blocks() == []
        assert sim.trails.choice.chosen == set() and sim.trails.choice.mode == mode


def check_deleted_chosen_ball_is_not_saved():
    def by_the_user(sim):
        sim.pause()
        sim._load_entity_into_editor("a")
        sim.control_section.entity_editor.delete_button.dispatch("on_release")

    # The second one doesn't tell the trails
    for delete in (by_the_user, lambda sim: sim.engine.remove_entity("a")):
        sim = _sim()
        _choose(sim, "a", "b")
        _run(sim, 5)
        delete(sim)
        path = _save_full(sim)
        trails = read_scene(path).trails
        assert trails.chosen == ["b"] and [block.ids for block in trails.blocks] == [["b"]]
        other = _sim()
        assert not _load(other, path).is_open
        assert other.trails.choice.chosen == {"b"} and len(_path(other, "b")) == 5


def check_damaged_trails_change_nothing():
    source = _sim(balls=[("n", 3.0)])
    _choose(source, "n")
    _run(source, 5)
    for path in (_save_full(source), _save_partial(source, ["n"])):
        scene = read_scene(path)
        scene.trails.blocks[0].positions[2, 0, 0] = np.nan
        write_scene(path, scene)
        sim = _sim()
        _choose(sim, "b")
        _run(sim, 20)
        sim._on_window_key_down(None, KEY_T, 0, "", [])
        sim._on_window_key_down(None, KEY_T, 0, "", [])

        def state():
            choice = sim.trails.choice
            return (
                sim.engine, sim.engine.get_render_data(), sim.engine.is_paused(), sim.simulation_time,
                [_path(sim, name) for name in "abn"], sim.trails.recorder.revision,
                sim.trails.recorder.step, set(choice.chosen), choice.mode,
                _mode_text(sim), _card_texts(sim), len(sim.scene.records),
            )

        before = state()
        assert before[7:9] == ({"b"}, "all") and len(before[4][1]) == 20
        dialog = _load(sim, path)
        assert dialog.is_open and "isn't a valid scene file" in dialog.message_label.text
        assert state() == before


def check_place_beyond_float32():
    for dims in (2, 3):
        for save in (_save_full, lambda sim: _save_partial(sim, ["a", "b", "box"])):
            sim = _sim(dims)
            _run(sim, 10)
            sim.pause()
            sim._load_entity_into_editor("a")
            editor = sim.control_section.entity_editor
            editor.group_buttons["Motion"].dispatch("on_release")
            for box, text in zip(editor.fields.fields["position"].inputs, ["1e39", "2", "2"]):
                box.text = text
            editor.fields.commit()
            assert sim.engine.get_ball_states().positions[0, 0] == 1e39
            _go_on(sim, 3)
            recorded = {name: _path(sim, name) for name in "ab"}
            assert any(not np.isfinite(piece[1]).all() for piece in recorded["a"])
            path = save(sim)

            other = _sim(dims, balls=[])
            assert not _load(other, path).is_open, other.scene.dialog.message_label.text
            assert set(other.engine.get_ball_states().ids) == {"a", "b"}
            assert _path(other, "b") == recorded["b"] and len(recorded["b"]) == 13
            finite = [p for p in recorded["a"] if np.isfinite(p[1:]).all()]
            assert _path(other, "a") == finite and len(finite) == 12


def check_trail_from_long_ago():
    # Files can claim anything up to the limit, and must still be drawn and saved again
    source = _sim()
    _run(source, 5)
    path = _save_full(source)
    scene = read_scene(path)
    scene.trails.blocks[0].steps_ago = 2**53
    scene.trails.mode = "all"
    write_scene(path, scene)
    sim = _sim()
    assert not _load(sim, path).is_open
    sim.on_draw()
    _go_on(sim, 3)
    assert not _load(_sim(), _save_full(sim)).is_open


def check_nothing_is_drawn_twice_after_a_merge():
    source = _sim(balls=[("n", 3.0)])
    _run(source, 290)
    source.engine.add_entity(_ball("late", 6.0))
    _run(source, 20)
    path = _save_partial(source, ["n", "late"])
    sim = _sim()
    _run(sim, 270)
    sim._on_window_key_down(None, KEY_T, 0, "", [])
    sim.on_draw()
    trails = sim.viewport_section.renderer.trails
    _load(sim, path)
    sim.on_draw()
    for _ in range(3):
        sent = trails.pieces_sent
        _go_on(sim, 1)
        # They all fit into one mesh, which is sent again as a whole
        ids = sim.engine.get_ball_states().ids
        assert len(ids) == 4
        assert trails.pieces_sent - sent == sum(len(_path(sim, name)) for name in ids)
"""


@pytest.mark.parametrize(
    "size, text",
    [
        (1, "0.1 MB"),
        (149_000, "0.1 MB"),
        (400_000, "0.4 MB"),
        (940_000, "0.9 MB"),
        (999_999, "1 MB"),
        (1_000_000, "1 MB"),
        (1_600_000, "2 MB"),
        (31_400_000, "31 MB"),
        (256_000_000, "256 MB"),
    ],
)
def test_format_size(size, text):
    assert format_size(size) == text


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
