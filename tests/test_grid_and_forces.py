"""What the grid and the force field look like, checked on the rendered pixels."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import warnings

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import (
    Ball,
    CentralGravityForce,
    KivyRenderer,
    LinearGravityForce,
    NumpyPhysicsEngine,
    SimulationConfig,
    Simulator,
    SpringTetherPBDForce,
    VortexForce,
)
from physics_sim.core import LayoutRegion, Viewport
from physics_sim.rendering.forces import FlowForces
from physics_sim.rendering.shared.text import TextTextureCache
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, ViewStyles

warnings.simplefilter("error", RuntimeWarning)
SIZE = (900, 620)
BOUNDS = (12.0, 8.0, 6.0)


def _renderer(dims, grid="ruled", forces="flow", show_forces=True):
    viewport = Viewport(LayoutRegion(0, 0, *SIZE), BOUNDS[:dims])
    renderer = KivyRenderer(viewport, view=ViewStyles(grid=grid, forces=forces))
    renderer.show_forces = show_forces
    return renderer


def _pixels(renderer):
    fbo = Fbo(size=SIZE, with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(renderer.layers.root)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4)
    fbo.remove(renderer.layers.root)
    return pixels[..., :3].astype(int)


def _field(function, overlays=()):
    def sample(points):
        return {"vector_field": function(np.asarray(points)), "overlays": list(overlays)}

    return sample


def _uniform(direction):
    return _field(lambda points: np.tile(np.array(direction, dtype=float), (len(points), 1)))


def _stronger_to_the_right(points):
    vectors = np.zeros_like(points)
    vectors[:, 1] = 0.2 + points[:, 0] ** 2
    return vectors


def _draw(renderer, sample, frames=1, entities=()):
    for _ in range(frames):
        renderer.render_frame(list(entities), sample)
    return _pixels(renderer)


def _on_screen(renderer, *place):
    return renderer.viewport.to_screen(np.array(place))


# ---------------------------------------------------------------- grid
def _darkness(pixels, x, y):
    x, y = int(round(x)), int(round(y))
    return 255 - pixels[y - 2 : y + 3, x - 2 : x + 3].min()


def check_grid_lines_are_where_the_coordinates_say():
    renderer = _renderer(2, show_forces=False)
    pixels = _draw(renderer, None)
    for x in (2.0, 4.0, 10.0):
        on = _darkness(pixels, *_on_screen(renderer, x, 3.3))
        off = _darkness(pixels, *_on_screen(renderer, x + 0.3, 3.3))
        assert on > off + 20, (x, on, off)

    renderer = _renderer(3, show_forces=False)
    for azimuth in (0.0, 1.0, 2.5, 4.0):
        renderer.viewport.orbit(azimuth, 0.1)
        pixels = _draw(renderer, None)
        for x in (2.0, 4.0, 8.0):
            on = _darkness(pixels, *_on_screen(renderer, x, 3.3, 0.0))
            off = _darkness(pixels, *_on_screen(renderer, x + 0.27, 3.3, 0.0))
            assert on > off + 12, (azimuth, x, on, off)


def check_each_grid_style_looks_different_and_can_be_hidden():
    for dims in (2, 3):
        images = []
        for style in GRID_STYLES:
            renderer = _renderer(dims, grid=style, show_forces=False)
            shown = _draw(renderer, None)
            renderer.toggle_grid()
            hidden = _draw(renderer, None)
            assert np.abs(shown - hidden).max() > 30, (dims, style)
            renderer.toggle_grid()
            assert (_draw(renderer, None) == shown).all()
            images += [shown]
        for i in range(3):
            assert np.abs(images[i] - images[i - 1]).max() > 25, (dims, i)


# ---------------------------------------------------------------- forces
def check_every_style_shows_a_field_and_hides_without_one():
    for dims in (2, 3):
        for style in FORCE_STYLES:
            renderer = _renderer(dims, forces=style)
            empty = _draw(renderer, _uniform([0.0] * dims), frames=3)
            shown = _draw(renderer, _field(_stronger_to_the_right), frames=40)
            assert (np.abs(shown - empty).max(axis=2) > 25).sum() > 500, (dims, style)
            again = _draw(renderer, _uniform([0.0] * dims), frames=3)
            assert (again == empty).all(), (dims, style, "field left behind")
            _draw(renderer, _field(_stronger_to_the_right), frames=3)
            renderer.toggle_forces()
            off = _draw(renderer, _field(_stronger_to_the_right))
            assert (off == empty).all(), (dims, style, "not hidden")


def check_broken_values_in_the_field_are_ignored():
    def broken(points):
        vectors = _stronger_to_the_right(points)
        vectors[::3] = np.nan
        vectors[1::5] = np.inf
        return vectors

    for dims in (2, 3):
        for style in FORCE_STYLES:
            renderer = _renderer(dims, forces=style)
            _draw(renderer, _field(broken), frames=5)
            entity = {"id": "b", "render_type": "sphere", "position": (6.0, 4.0, 3.0)[:dims], "radius": 0.5, "color": (200, 30, 30)}
            _draw(renderer, _field(broken), entities=[entity] if dims == 3 else [])


def check_stronger_places_are_darker_in_the_heat_map():
    for dims in (2, 3):
        renderer = _renderer(dims, grid="minimal", forces="heat")
        renderer.toggle_grid()
        pixels = _draw(renderer, _field(_stronger_to_the_right))
        if dims == 2:
            points = [_on_screen(renderer, x, 4.0) for x in (1.0, 11.0)]
        else:
            points = [_on_screen(renderer, x, 4.0, 3.0) for x in (1.5, 10.5)]
        weak, strong = (pixels[int(y) - 9 : int(y) + 9, int(x) - 9 : int(x) + 9, 0].mean() for x, y in points)
        assert strong < weak - 30, (dims, weak, strong)


def check_flow_moves_along_the_force():
    for dims in (2, 3):
        renderer = _renderer(dims, forces="flow")
        renderer.clock = iter(np.arange(0.0, 100.0, 1.0 / 60.0)).__next__
        sample = _uniform([3.0, 0.0, 0.0][:dims])
        view = FlowForces(renderer.layers, TextTextureCache(), np.random.default_rng(1))
        renderer.forces = view
        _draw(renderer, sample, frames=3)
        before = view.particles.copy()
        _draw(renderer, sample, frames=1)
        moved = view.particles - before
        survived = np.abs(moved).max(axis=1) < 0.1  # the others restarted elsewhere
        assert survived.mean() > 0.8
        assert (moved[survived, 0] > 0).all() and np.abs(moved[survived, 1:]).max() < 1e-9


def _sphere(entity_id, position, color=(240, 240, 240)):
    return {"id": entity_id, "render_type": "sphere", "position": position, "radius": 0.5, "color": color}


def check_heat_glass_tints_balls_behind_it_but_not_in_front():
    # A strong core in the middle of the box, with balls on the camera's line through it
    center = np.array(BOUNDS) / 2

    def core(points):
        vectors = np.zeros_like(points)
        vectors[:, 2] = 9.0 * np.exp(-np.sum((points - center) ** 2, axis=1) / 2.0) + 0.01
        return vectors

    def color_of(position, sample):
        renderer = _renderer(3, forces="heat")
        pixels = _draw(renderer, sample, entities=[_sphere("b", tuple(position))])
        x, y = _on_screen(renderer, *position)
        return pixels[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3].mean(axis=(0, 1))

    towards_camera = _renderer(3).viewport.camera.towards_viewer
    calm = _uniform([0.0, 0.0, 0.0])
    front, back = center + 2.6 * towards_camera, center - 2.6 * towards_camera
    tint_front = np.abs(color_of(front, _field(core)) - color_of(front, calm)).max()
    tint_back = np.abs(color_of(back, _field(core)) - color_of(back, calm)).max()
    assert tint_back > 80 and tint_front < 25, (tint_front, tint_back)


def check_even_field_has_fog_but_no_shells():
    renderer = _renderer(3, forces="heat")
    for strength in (9.81, 1.0, 3.3, 0.07):
        _draw(renderer, _uniform([0.0, 0.0, -strength]))
        points = np.random.default_rng(2).uniform(0.2, 1.0, (200, 3)) * (11.0, 7.0, 5.0)
        opacity = renderer.forces.tint_at(points)[:, 3]
        assert 0.02 < opacity.max() < 0.5, (strength, opacity.max())
        # The same amount of fog per length everywhere, so it only depends on the depth
        towards = renderer.viewport.camera.towards_viewer
        deeper = renderer.forces.tint_at(points - 0.05 * towards)[:, 3]
        assert np.abs(deeper - opacity).max() < 0.01, (strength, np.abs(deeper - opacity).max())


def check_markers_of_forces_are_drawn():
    markers = [
        {"kind": "circle", "position": [3.0, 4.0, 3.0], "radius": 1.0, "color": (200, 30, 30)},
        {"kind": "dashed_circle", "position": [9.0, 4.0, 3.0], "radius": 1.5, "color": (30, 150, 30)},
        {"kind": "text", "position": [3.0, 4.0, 3.0], "text": "M=2.0", "color": (30, 30, 30), "size": 10},
    ]
    for dims in (2, 3):
        overlays = [dict(m, position=m["position"][:dims]) for m in markers]
        plain = _draw(_renderer(dims), _uniform([0.0] * dims))
        zero = _field(np.zeros_like, overlays)
        drawn = _draw(_renderer(dims), zero)
        red = (drawn[..., 0] > 150) & (drawn[..., 1] < 90)
        green = (drawn[..., 1] > 110) & (drawn[..., 0] < 100) & (drawn[..., 2] < 100)
        assert red.sum() > 100 and green.sum() > 100, (dims, red.sum(), green.sum())
        assert (drawn != plain).any()


# ---------------------------------------------------------------- in the app
def _sim(dims, style):
    config = SimulationConfig(
        screen_width=1100, screen_height=700, sim_width=12.0, sim_height=8.0, sim_depth=6.0,
        view=ViewStyles(forces=style),
    )
    engine = NumpyPhysicsEngine(bounds=BOUNDS[:dims])
    engine.add_entity(Ball(np.full(dims, 2.0), np.zeros(dims), entity_id="b"))
    sim = Simulator(config, engine)
    sim.setup()
    sim.on_key_press("f")
    return sim


def check_app_shows_force_changes_on_the_next_frame():
    for dims in (2, 3):
        sim = _sim(dims, "heat")
        seen = []
        original = sim.engine.get_forces_render_data

        def spy(points):
            data = original(points)
            seen.append(data["vector_field"][0].copy())
            return data

        sim.engine.get_forces_render_data = spy
        force = LinearGravityForce()
        sim.engine.add_force(force)
        sim.on_update(1.0 / 60.0)
        before = seen[-1]
        force.update_parameters({"acceleration": [5.0] + [0.0] * (dims - 1)})
        sim.on_update(1.0 / 60.0)
        assert before[-1] < -9 and seen[-1][0] == 5.0, (before, seen[-1])


def check_app_survives_switching_everything():
    for style in FORCE_STYLES:
        sim = _sim(2, style)
        for _ in range(2):
            center = np.array(sim.engine.bounds) / 2
            for force in (CentralGravityForce(center=center), VortexForce(center=center), SpringTetherPBDForce(center=center)):
                sim.engine.add_force(force)
                sim.on_update(1.0 / 60.0)
            renderer = sim.viewport_section.renderer
            renderer.viewport.orbit(0.5, 0.2)
            renderer.set_region(0, 0, 0, 0)
            sim.on_update(1.0 / 60.0)
            renderer.set_region(10, 20, 500, 300)
            sim.on_update(1.0 / 60.0)
            sim.on_key_press("f")
            sim.on_update(1.0 / 60.0)
            sim.on_key_press("f")
            sim.toggle_dimensions()
            sim.on_update(1.0 / 60.0)
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
