"""The ring drawn on rotating 3D balls must follow the ball's orientation."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import math

import numpy as np
from kivy.graphics import Line

from physics_sim import Ball, NumpyPhysicsEngine, SimulationConfig, Simulator

BOUNDS = (12.0, 8.0, 6.0)
ORIENTATIONS = [
    (0.0, 0.0, 0.0),
    (1e-9, 0.0, 0.0),
    (math.pi / 2, 0.0, 0.0),
    (0.0, math.pi, 0.0),
    (0.3, -1.2, 2.5),
    (-40.0, 25.0, 60.0),
]


def _sim(rotating):
    cfg = SimulationConfig(
        screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0
    )
    engine = NumpyPhysicsEngine(bounds=BOUNDS)
    rng = np.random.default_rng(5)
    for i, orientation in enumerate(ORIENTATIONS):
        engine.add_entity(
            Ball(
                rng.uniform(1.0, 5.0, 3),
                np.zeros(3),
                radius=0.2 + 0.1 * i,
                enable_rotation=rotating(i),
                orientation=np.array(orientation),
                entity_id=f"b{i}",
            )
        )
    sim = Simulator(cfg, engine)
    sim.setup()
    return sim


def _rotate(vec, rot_vec):
    angle = np.linalg.norm(rot_vec)
    if angle < 1e-8:
        return vec
    k = rot_vec / angle
    return (
        vec * math.cos(angle)
        + np.cross(k, vec) * math.sin(angle)
        + k * np.dot(k, vec) * (1.0 - math.cos(angle))
    )


def _expected_ring(renderer, data):
    points = []
    for k in range(19):
        a = 2.0 * math.pi * k / 18
        local = data["radius"] * np.array([math.cos(a), math.sin(a), 0.0])
        world = np.array(data["position"]) + _rotate(local, np.array(data["orientation"]))
        points.extend(renderer.project_3d(*world)[:2])
    return points


def _drawn_rings(renderer):
    lines = [i for i in leaves(renderer.entities_group) if isinstance(i, Line)]
    return [line.points for line in lines if len(line.points) == 2 * 19]


def _assert_rings(sim, rotating_count):
    renderer = sim.viewport_section.renderer
    data = sim.engine.get_render_data()
    renderer.render_entities(data)
    # Balls are drawn back to front.
    data.sort(key=lambda d: renderer.project_3d(*d["position"])[2], reverse=True)
    expected = [_expected_ring(renderer, d) for d in data if d["enable_rotation"]]
    drawn = _drawn_rings(renderer)
    assert len(expected) == len(drawn) == rotating_count, (len(expected), len(drawn))
    if expected:
        np.testing.assert_allclose(drawn, expected, rtol=0, atol=1e-3)


def check_rings_match_orientation():
    _assert_rings(_sim(lambda i: True), len(ORIENTATIONS))


def check_rings_follow_the_camera():
    sim = _sim(lambda i: True)
    sim.viewport_section.renderer.orbit_camera(0.7, -0.4)
    sim.viewport_section.renderer.zoom_camera(3.0)
    _assert_rings(sim, len(ORIENTATIONS))


def check_only_rotating_balls_get_their_own_ring():
    _assert_rings(_sim(lambda i: i % 2 == 0), 3)


def check_no_rings_without_rotation():
    _assert_rings(_sim(lambda i: False), 0)


def check_projecting_many_points_matches_one_by_one():
    renderer = _sim(lambda i: True).viewport_section.renderer
    points = np.random.default_rng(1).uniform(-60.0, 60.0, (40, 5, 3))
    expected = [[renderer.project_3d(*p) for p in row] for row in points]
    np.testing.assert_allclose(renderer.project_points_3d(points), expected, rtol=1e-12, atol=1e-12)
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
