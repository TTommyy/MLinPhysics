"""3D shapes are reused between frames without leaving anything behind."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import KivyRenderer
from physics_sim.core import LayoutRegion

SIZE = (480, 360)


def _renderer(dims=3):
    return KivyRenderer(LayoutRegion(0, 0, *SIZE), 12.0, 8.0, sim_depth=6.0, dimensions=dims)


def _pixels(renderer):
    fbo = Fbo(size=SIZE, with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(renderer.entities_group)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4).astype(int)
    fbo.remove(renderer.entities_group)
    return pixels


def _ball(i, pos, rotating=True, static=False, radius=0.6):
    data = {
        "id": f"b{i}",
        "render_type": "sphere_static" if static else "sphere",
        "position": pos,
        "radius": radius,
        "color": (40 * i % 256, 90, 200 - 30 * i % 200),
    }
    if not static:
        data.update(enable_rotation=rotating, orientation=(0.4 * i, 1.0, -0.3 * i))
    return data


def _box(i, pos, size=1.5):
    return {
        "id": f"box{i}",
        "render_type": "box",
        "position": pos,
        "width": size,
        "height": size,
        "depth": size * 1.3,
        "color": (20, 160, 60),
    }


BALLS = [_ball(i, (1.5 + 1.7 * i, 2.0 + 0.8 * i, 1.0 + 0.7 * i)) for i in range(6)]
FRAMES = {
    "balls": BALLS,
    "reversed": BALLS[::-1],
    "fewer balls": BALLS[:2],
    "rotation off": [dict(b, enable_rotation=False) for b in BALLS],
    "on the floor, no shadow": [dict(b, position=(*b["position"][:2], 0.1)) for b in BALLS],
    "box behind": [_ball(1, (6.0, 2.0, 3.0)), _box(1, (6.0, 6.0, 3.0)), _ball(2, (4.0, 3.0, 2.0))],
    "box in front": [_ball(1, (6.0, 6.0, 3.0)), _box(1, (6.0, 2.0, 3.0)), _ball(2, (4.0, 3.0, 2.0))],
    "two boxes": [_box(1, (3.0, 3.0, 2.0)), _box(2, (8.0, 5.0, 3.0), size=2.0)],
    "static sphere": [_ball(3, (6.0, 4.0, 3.0), static=True), _ball(4, (3.0, 4.0, 3.0))],
    "same depth": [_ball(i, (6.0, 4.0, 3.0), radius=0.4 + 0.2 * i) for i in range(3)],
    "nothing": [],
}


def _assert_same_as_fresh(renderer, data, label):
    fresh = _renderer()
    fresh.camera_azimuth, fresh.camera_elevation = renderer.camera_azimuth, renderer.camera_elevation
    fresh._update_camera_basis()
    fresh.selected_entity_ids = renderer.selected_entity_ids
    fresh.render_entities(data)
    difference = np.abs(_pixels(renderer) - _pixels(fresh)).max()
    assert difference == 0, (label, difference)


def check_every_frame_matches_a_fresh_renderer():
    renderer = _renderer()
    for before in FRAMES:
        for after in FRAMES:
            renderer.render_entities(FRAMES[before])
            renderer.render_entities(FRAMES[after])
            _assert_same_as_fresh(renderer, FRAMES[after], (before, after))


def check_selection_is_updated():
    renderer = _renderer()
    frame = FRAMES["box behind"]
    renderer.render_entities(frame)
    plain = _pixels(renderer)
    renderer.selected_entity_ids = {"b1", "box1"}
    renderer.render_entities(frame)
    assert np.abs(_pixels(renderer) - plain).max() > 0
    _assert_same_as_fresh(renderer, frame, "selected")
    renderer.selected_entity_ids = set()
    renderer.render_entities(frame)
    assert np.abs(_pixels(renderer) - plain).max() == 0


def check_camera_move_updates_every_shape():
    renderer = _renderer()
    frame = FRAMES["box behind"]
    for elevation in (0.0, -0.9, 0.8):  # includes looking up from below the floor
        renderer.render_entities(frame)
        renderer.orbit_camera(1.1, elevation)
        renderer.render_entities(frame)
        _assert_same_as_fresh(renderer, frame, elevation)


def check_color_change_is_drawn():
    renderer = _renderer()
    renderer.render_entities(BALLS + FRAMES["two boxes"])
    recolored = [dict(d, color=(250, 120, 5)) for d in BALLS + FRAMES["two boxes"]]
    renderer.render_entities(recolored)
    _assert_same_as_fresh(renderer, recolored, "recolored")


def check_switching_modes_clears_the_other_modes_shapes():
    flat = [{"id": "f", "render_type": "circle", "position": (4.0, 4.0), "radius": 1.0, "color": (9, 9, 200)}]
    renderer = _renderer()
    renderer.render_entities(BALLS)
    renderer.set_dimensions(2)
    renderer.render_entities(flat)
    flat_only = _renderer(2)
    flat_only.render_entities(flat)
    assert np.abs(_pixels(renderer) - _pixels(flat_only)).max() == 0
    renderer.set_dimensions(3)
    renderer.render_entities(BALLS)
    _assert_same_as_fresh(renderer, BALLS, "back to 3D")


def check_shapes_are_reused():
    renderer = _renderer()
    renderer.render_entities(FRAMES["box behind"])
    # Kivy adds its own texture-binding instructions, so compare the set of objects.
    before = {id(i): i for i in leaves(renderer.entities_group)}
    assert before
    renderer.render_entities(FRAMES["box in front"])
    after = {id(i): i for i in leaves(renderer.entities_group)}
    assert before.keys() == after.keys()
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
