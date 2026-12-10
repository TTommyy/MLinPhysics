"""Multi-select highlights and the viewport selection gesture."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
from physics_sim import KivyRenderer
from physics_sim.core import LayoutRegion
from physics_sim.rendering._shape_renderer_mixin import OUTLINE_COLOR, SELECTION_COLOR
from physics_sim.ui.sections import ViewportSection

BALLS_2D = [
    {"id": i, "render_type": "circle", "position": (x, 2.0), "radius": 0.5, "color": (1, 2, 3)}
    for i, x in (("a", 2.0), ("b", 4.0), ("c", 6.0))
]


def _viewport(dims=2):
    return ViewportSection(LayoutRegion(0, 0, 640, 480), 12.0, 8.0, sim_depth=6.0, dimensions=dims)


def _recording(viewport):
    calls = {"click": [], "circle": [], "preview": []}
    viewport.on_click = lambda *a: calls.setdefault("normal", []).append(a)
    viewport.on_selection_click = lambda x, y: calls["click"].append((x, y))
    viewport.on_selection_circle = lambda *a: calls["circle"].append(a)

    def preview(*a):
        calls["preview"].append(a)
        return 4

    viewport.on_selection_preview = preview
    return calls


def _group_size(viewport):
    return len(viewport.renderer.selection_group.children)


def check_selected_set_highlights_every_entity():
    renderer = _viewport().renderer
    renderer.selected_entity_ids = {"a", "c"}
    renderer.render_entities(BALLS_2D)
    outlines = [tuple(s["outline_color"].rgba) for s in renderer._entity_pool]
    assert outlines == [SELECTION_COLOR, OUTLINE_COLOR, SELECTION_COLOR]


def check_selected_set_highlights_in_3d():
    renderer = _viewport(3).renderer
    data = [
        {"id": "a", "render_type": "sphere", "position": (2.0, 2.0, 2.0), "radius": 0.5, "color": (1, 2, 3)},
        {"id": "b", "render_type": "box", "position": (4.0, 4.0, 2.0), "width": 1.0, "height": 1.0, "depth": 1.0, "color": (1, 2, 3)},
    ]
    renderer.render_entities(data)
    plain = [c.rgba[:] for c in renderer.entities_group.children if c.__class__.__name__ == "Color"]
    renderer.selected_entity_ids = {"a", "b"}
    renderer.render_entities(data)
    picked = [c.rgba[:] for c in renderer.entities_group.children if c.__class__.__name__ == "Color"]
    assert list(SELECTION_COLOR) not in [list(c) for c in plain]
    assert [list(c) for c in picked].count(list(SELECTION_COLOR)) == 2


def check_screen_positions_match_projection_2d():
    renderer = _viewport().renderer
    result = renderer.entity_screen_positions(BALLS_2D[:1])
    assert result == [("a", renderer.physics_to_screen_x(2.0), renderer.physics_to_screen_y(2.0))]


def check_screen_positions_match_projection_3d():
    renderer = _viewport(3).renderer
    data = [{"id": "a", "position": (2.0, 3.0, 4.0)}]
    sx, sy, _, _ = renderer.project_3d(2.0, 3.0, 4.0)
    assert renderer.entity_screen_positions(data) == [("a", sx, sy)]


def check_short_press_is_click():
    viewport = _viewport()
    viewport.selection_mode = True
    calls = _recording(viewport)
    touch = FakeTouch(100, 100)
    assert viewport.on_touch_down(touch)
    touch.move(103, 100)
    viewport.on_touch_move(touch)
    assert viewport.on_touch_up(touch)
    assert calls["click"] == [(100.0, 100.0)]
    assert calls["circle"] == []
    assert calls["preview"] == []
    assert "normal" not in calls


def check_drag_is_circle():
    viewport = _viewport()
    viewport.selection_mode = True
    calls = _recording(viewport)
    touch = FakeTouch(100, 100)
    viewport.on_touch_down(touch)
    touch.move(150, 100)
    viewport.on_touch_move(touch)
    viewport.on_touch_up(touch)
    assert calls["circle"] == [(100.0, 100.0, 50.0)]
    assert calls["click"] == []


def check_preview_updates_circle_and_count():
    viewport = _viewport()
    viewport.selection_mode = True
    calls = _recording(viewport)
    touch = FakeTouch(100, 100)
    viewport.on_touch_down(touch)
    touch.move(100, 130)
    viewport.on_touch_move(touch)
    assert calls["preview"] == [(100.0, 100.0, 30.0)]
    assert viewport.circle_count_label.text == "+4"
    assert viewport.circle_count_label.opacity == 1
    assert _group_size(viewport) > 0


def check_circle_clears_on_release():
    viewport = _viewport()
    viewport.selection_mode = True
    _recording(viewport)
    touch = FakeTouch(100, 100)
    viewport.on_touch_down(touch)
    touch.move(100, 130)
    viewport.on_touch_move(touch)
    viewport.on_touch_up(touch)
    assert _group_size(viewport) == 0
    assert viewport.circle_count_label.opacity == 0


def check_leaving_selection_mode_cancels_drag():
    viewport = _viewport()
    viewport.selection_mode = True
    calls = _recording(viewport)
    touch = FakeTouch(100, 100)
    viewport.on_touch_down(touch)
    touch.move(100, 130)
    viewport.on_touch_move(touch)
    viewport.selection_mode = False
    viewport.on_touch_up(touch)
    assert calls["circle"] == []
    assert calls["click"] == []
    assert _group_size(viewport) == 0


def check_normal_mode_still_uses_on_click():
    viewport = _viewport()
    calls = _recording(viewport)
    touch = FakeTouch(100, 100)
    viewport.on_touch_down(touch)
    touch.move(200, 100)
    viewport.on_touch_move(touch)
    viewport.on_touch_up(touch)
    assert calls["normal"] == [(100.0, 100.0, "left")]
    assert calls["circle"] == []


def check_press_outside_viewport_is_ignored():
    viewport = _viewport()
    viewport.selection_mode = True
    calls = _recording(viewport)
    touch = FakeTouch(5000, 5000)
    viewport.on_touch_down(touch)
    viewport.on_touch_up(touch)
    assert calls["click"] == []


def check_right_button_still_orbits_in_selection_3d():
    viewport = _viewport(3)
    viewport.selection_mode = True
    calls = _recording(viewport)
    before = viewport.renderer.camera_azimuth
    touch = FakeTouch(100, 100, button="right")
    viewport.on_touch_down(touch)
    touch.move(150, 100)
    viewport.on_touch_move(touch)
    viewport.on_touch_up(touch)
    assert viewport.renderer.camera_azimuth != before
    assert calls["circle"] == []
    assert calls["click"] == []


def check_selecting_border_toggles():
    viewport = _viewport()
    viewport.renderer.set_selecting(True)
    assert _group_size(viewport) > 0
    viewport.renderer.set_selecting(False)
    assert _group_size(viewport) == 0


def check_border_survives_while_circle_clears():
    renderer = _viewport().renderer
    renderer.set_selecting(True)
    with_border = len(renderer.selection_group.children)
    renderer.show_selection_circle(50.0, 50.0, 20.0)
    assert len(renderer.selection_group.children) > with_border
    renderer.clear_selection_circle()
    assert len(renderer.selection_group.children) == with_border


def check_right_click_leaves_no_red_dot():
    # Kivy's mouse provider leaves a simulated touch, drawn as a red dot, after a right click.
    from kivy.config import Config
    from kivy.core.window import Window
    from kivy.input.factory import MotionEventFactory

    from physics_sim import NumpyPhysicsEngine, SimulationConfig, Simulator

    Simulator(SimulationConfig(), NumpyPhysicsEngine(bounds=(12.0, 8.0)))
    provider_id, args = Config.get("input", "mouse").split(",", 1)
    provider = MotionEventFactory.get(provider_id)("mouse", args)
    provider.on_mouse_press(Window, 100, 100, "right", [])
    provider.on_mouse_release(Window, 100, 100, "right", [])
    assert provider.touches == {}


def check_message_can_be_shown_and_replaced():
    viewport = _viewport()
    assert viewport.message_label.opacity == 0
    viewport.show_message("first")
    viewport.show_message("second", is_error=True)
    assert viewport.message_label.text == "second"
    assert viewport.message_label.opacity == 1


def check_hint_shows_and_hides():
    viewport = _viewport()
    viewport.set_hint("hello")
    assert viewport.hint_label.text == "hello"
    assert viewport.hint_label.opacity == 1
    viewport.set_hint("")
    assert viewport.hint_label.opacity == 0
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
