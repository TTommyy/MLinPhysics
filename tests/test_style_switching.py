"""Switching styles while running looks the same as starting with them."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
from dataclasses import replace

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import KivyRenderer, NumpyPhysicsEngine, SimulationConfig, Simulator
from physics_sim.core import LayoutRegion, Viewport
from physics_sim.textures import TEXTURE_ENV_VARS, TEXTURE_STYLES, EntityTextures
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, TRAIL_STYLES, ViewStyles

SIZE = (480, 360)
BOUNDS = (12.0, 8.0, 6.0)


def _renderer(dims, view=ViewStyles(), textures=EntityTextures()):
    viewport = Viewport(LayoutRegion(0, 0, *SIZE), BOUNDS[:dims])
    renderer = KivyRenderer(viewport, textures, view, clock=lambda: 3.0)
    renderer.show_forces = True
    return renderer


def _entities(dims):
    def place(*p):
        return p[:dims]
    disc, box = ("sphere", "box") if dims == 3 else ("circle", "rectangle")
    ball = {"render_type": disc, "radius": 0.9, "color": (200, 60, 60)}
    turn = (0.3, 0.5, 0.7) if dims == 3 else 0.5
    return [
        dict(ball, id="a", position=place(2.0, 2.0, 2.0), enable_rotation=False, orientation=turn),
        dict(ball, id="b", position=place(5.0, 5.0, 3.0), enable_rotation=True, orientation=turn),
        dict(ball, id="c", position=place(8.0, 2.0, 2.0), render_type=disc + "_static"),
        {"id": "d", "render_type": box, "position": place(10.0, 6.0, 3.0), "width": 1.6,
         "height": 1.6, "depth": 1.6, "color": (20, 160, 60)},
    ]


def _pull(points):
    to_middle = np.array(BOUNDS[: points.shape[1]]) / 2 - points
    return {"vector_field": to_middle, "overlays": []}


def _pixels(renderer):
    renderer.render_frame(_entities(renderer.viewport.dimensions), _pull)
    fbo = Fbo(size=SIZE, with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(renderer.layers.root)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8).astype(int)
    fbo.remove(renderer.layers.root)
    return pixels


def _check_switching(styles, fresh, switch):
    for dims in (2, 3):
        renderer = _renderer(dims)
        _pixels(renderer)
        seen = []
        for style in (*styles[1:], *styles):  # every style, also after having been used before
            switch(renderer, style)
            seen.append(_pixels(renderer))
            difference = np.abs(seen[-1] - _pixels(fresh(dims, style))).max()
            assert difference == 0, (dims, style, difference)
        assert all((a != b).any() for a, b in zip(seen, seen[1:])), dims


def check_grid():
    _check_switching(
        GRID_STYLES,
        lambda dims, style: _renderer(dims, ViewStyles(grid=style)),
        lambda renderer, style: renderer.set_grid_style(style),
    )


def check_forces():
    # Flow starts at random places, so it can't be compared
    styles = [s for s in FORCE_STYLES if s != "flow"]
    for dims in (2, 3):
        renderer = _renderer(dims)
        _pixels(renderer)
        for style in (*styles, *reversed(styles)):
            renderer.set_force_style(style)
            fresh = _renderer(dims, ViewStyles(forces=style))
            assert (_pixels(renderer) == _pixels(fresh)).all(), (dims, style)
            assert renderer.forces.get_name() == style


def check_textures():
    for kind in TEXTURE_ENV_VARS:
        _check_switching(
            [EntityTextures().ball, *(s for s in TEXTURE_STYLES if s != EntityTextures().ball)],
            lambda dims, style: _renderer(dims, textures=replace(EntityTextures(), **{kind: style})),
            lambda renderer, style: renderer.set_texture(kind, style),
        )


def check_textures_of_different_kinds_add_up():
    renderer = _renderer(2)
    renderer.set_texture("ball", "glass")
    renderer.set_texture("rectangle", "flat")
    fresh = _renderer(2, textures=EntityTextures(ball="glass", rectangle="flat"))
    assert (_pixels(renderer) == _pixels(fresh)).all()


# ---------------------------------------------------------------- in the app
def _sim(**config):
    cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, **config)
    sim = Simulator(cfg, NumpyPhysicsEngine(bounds=(12.0, 8.0)))
    sim.setup()
    return sim


def check_style_buttons_go_through_all_styles():
    sim = _sim()
    renderer = sim.viewport_section.renderer
    for part, names in (("grid", GRID_STYLES), ("forces", FORCE_STYLES), ("trails", TRAIL_STYLES)):
        button = sim.control_section.style_controls.style_buttons[part]
        assert button.text == f"{names[0]} ›"
        for name in (*names[1:], names[0]):
            button.dispatch("on_release")
            assert (button.text, getattr(renderer, part).get_name()) == (f"{name} ›", name)
            sim.on_draw()


def check_texture_buttons():
    sim = _sim(textures=EntityTextures(circle="glass"))
    calls = []
    sim.viewport_section.renderer.set_texture = lambda *args: calls.append(args)
    buttons = sim.control_section.style_controls.texture_buttons
    assert set(buttons) == set(TEXTURE_ENV_VARS)
    assert (buttons["circle"].text, buttons["ball"].text) == ("glass ›", "matte ›")
    buttons["circle"].dispatch("on_release")
    buttons["rotating_ball"].dispatch("on_release")
    assert calls == [("circle", "flat"), ("rotating_ball", "glossy")]
    assert (buttons["circle"].text, buttons["rotating_ball"].text) == ("flat ›", "glossy ›")


def check_styles_start_with_the_config_and_survive_switching_dimensions():
    sim = _sim(view=ViewStyles(grid="dots", forces="heat", trails="fade"))
    buttons = sim.control_section.style_controls.style_buttons
    assert [b.text for b in buttons.values()] == ["dots ›", "heat ›", "fade ›"]
    buttons["grid"].dispatch("on_release")
    sim.toggle_dimensions()
    assert sim.viewport_section.renderer.grid.get_name() == "minimal" and buttons["grid"].text == "minimal ›"


def check_grid_button_still_hides_the_new_style():
    sim = _sim()
    sim.control_section.style_controls.grid_button.dispatch("on_release")
    sim.control_section.style_controls.style_buttons["grid"].dispatch("on_release")
    assert not sim.viewport_section.renderer.show_grid
    assert sim.control_section.style_controls.grid_button.text == "Grid: OFF"


def check_pause_button():
    sim = _sim()
    button = sim.control_section.speed_controls.pause_button
    assert button.text == "RUNNING"
    button.dispatch("on_release")
    assert button.text == "PAUSED" and sim.engine.is_paused()
    sim._on_window_key_down(None, 32, 0, "", [])
    assert button.text == "RUNNING" and not sim.engine.is_paused()
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
