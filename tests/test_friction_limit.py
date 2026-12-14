"""Friction stops balls from sliding. It never pushes them the other way."""

import numpy as np
import pytest

from physics_sim import Ball, CircleObstacle, NumpyPhysicsEngine, RectangleObstacle

BOUNDS = (20.0, 20.0, 20.0)
DT = 0.001


def _ball(dims, name, position, velocity, friction=1.0, **kwargs):
    settings = {"radius": 0.5, "restitution": 1.0, "enable_rotation": False} | kwargs
    return Ball(
        np.array(position[:dims]), np.array(velocity[:dims]),
        friction_coefficient=friction, entity_id=name, **settings,
    )  # fmt: skip


def _box(dims, x, width, friction):
    return RectangleObstacle(
        np.array([x, 2.0, 10.0][:dims]), width, 2.0, depth=10.0 if dims == 3 else None,
        friction_coefficient=friction,
    )  # fmt: skip


def _circle(dims, friction):
    return CircleObstacle(np.array([10.0, 2.0, 10.0][:dims]), 1.0, friction_coefficient=friction)


def _land(dims, obstacles, velocity, friction):
    """A ball that hits the top of the obstacles, at y = 3, and is gone before the next hit."""
    engine = NumpyPhysicsEngine(BOUNDS[:dims])
    for obstacle in obstacles:
        engine.add_entity(obstacle)
    engine.add_entity(_ball(dims, "b", (10.0, 3.499, 10.0), velocity, friction))
    engine.step(DT)
    after = engine.get_entity_for_editing("b").velocity
    assert after[1] > 0.0, "the ball must have hit"
    return after


@pytest.mark.parametrize("dims", (2, 3))
def test_box_stops_a_sliding_ball(dims):
    after = _land(dims, [_box(dims, 10.0, 10.0, 1.0)], (1.0, -10.0, 0.5), 1.0)
    assert np.delete(after, 1) == pytest.approx(np.zeros(dims - 1), abs=1e-9)
    assert after[1] == pytest.approx(10.0)


@pytest.mark.parametrize("dims", (2, 3))
def test_circle_stops_a_sliding_ball(dims):
    after = _land(dims, [_circle(dims, 1.0)], (1.0, -10.0, 0.5), 1.0)
    # The contact isn't exactly at the top, because the ball has moved a little
    assert np.delete(after, 1) == pytest.approx(np.zeros(dims - 1), abs=0.02)


@pytest.mark.parametrize("dims", (2, 3))
def test_where_two_boxes_meet(dims):
    boxes = [_box(dims, 7.5, 5.0, 1.0), _box(dims, 12.5, 5.0, 1.0)]
    after = _land(dims, boxes, (0.0, -10.0, 1.0) if dims == 3 else (0.01, -10.0), 1.0)
    along = after[-1] if dims == 3 else after[0]
    assert along == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("dims", (2, 3))
def test_weak_friction_is_still_friction_times_impulse(dims):
    after = _land(dims, [_box(dims, 10.0, 10.0, 0.1)], (5.0, -10.0, 0.0), 0.1)
    assert after[0] == pytest.approx(5.0 - 0.1 * 20.0)


def _collide(dims, *balls):
    engine = NumpyPhysicsEngine(BOUNDS[:dims])
    for ball in balls:
        engine.add_entity(ball)
    momentum = sum(ball.mass * ball.velocity for ball in balls)
    energy = engine.get_energies()["kinetic"]
    engine.step(DT)
    after = [engine.get_entity_for_editing(ball.id) for ball in balls]
    assert sum(b.mass * b.velocity for b in after) == pytest.approx(momentum)
    assert engine.get_energies()["kinetic"] <= energy * (1 + 1e-9)
    return [ball.velocity for ball in after]


@pytest.mark.parametrize("dims", (2, 3))
@pytest.mark.parametrize("mass", (1.0, 5.0))
def test_two_balls_stop_sliding_along_each_other(dims, mass):
    a, b = _collide(
        dims,
        _ball(dims, "a", (10.0, 10.0, 10.0), (10.0, 1.0, 0.5), mass=mass),
        _ball(dims, "b", (10.999, 10.0, 10.0), (-10.0, 0.0, 0.0)),
    )
    assert a[0] < b[0]
    assert (a - b)[1:] == pytest.approx(np.zeros(dims - 1), abs=0.05)


@pytest.mark.parametrize("dims", (2, 3))
def test_weak_friction_between_balls_is_still_friction_times_impulse(dims):
    a, b = _collide(
        dims,
        _ball(dims, "a", (10.0, 10.0, 10.0), (10.0, 4.0, 0.0), friction=0.1),
        _ball(dims, "b", (10.99, 10.0, 10.0), (-10.0, 0.0, 0.0), friction=0.1),
    )
    # The impulse is 20, and the tiny tilt of the contact adds a bit
    assert (a[1], b[1]) == (pytest.approx(2.0, abs=0.1), pytest.approx(2.0, abs=0.1))


@pytest.mark.parametrize("dims", (2, 3))
def test_ball_between_two_others_is_not_thrown_back(dims):
    left, middle, right = _collide(
        dims,
        _ball(dims, "l", (9.001, 10.0, 10.0), (10.0, 0.0, 0.0)),
        _ball(dims, "m", (10.0, 10.0, 10.0), (0.0, 1.0, 0.0)),
        _ball(dims, "r", (10.999, 10.0, 10.0), (-10.0, 0.0, 0.0)),
    )
    assert middle[1] > -0.05
    assert left[1] > -0.05 and right[1] > -0.05
