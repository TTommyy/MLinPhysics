"""Switching styles while running looks the same as starting with them."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
from dataclasses import replace

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import KivyRenderer
from physics_sim.core import LayoutRegion, Viewport
from physics_sim.textures import TEXTURE_ENV_VARS, TEXTURE_STYLES, EntityTextures
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, ViewStyles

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
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
