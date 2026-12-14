import subprocess
import sys

import numpy as np
import pytest

from physics_sim import Ball, CircleObstacle, LinearGravityForce, NumpyPhysicsEngine
from physics_sim.simulation.sim_clock import SimClock
from physics_sim.speeds import DEFAULT_SPEED, SPEEDS, format_speed

TIMESTEP = 1 / 60


class FakeTimer:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def steps_after(clock, frames, seconds):
    count = 0

    def step():
        nonlocal count
        count += 1

    for _ in range(frames):
        clock.run(seconds, step)
    return count


def test_real_time():
    assert steps_after(SimClock(TIMESTEP, FakeTimer()), 60, 1 / 60) == 60
    assert abs(steps_after(SimClock(TIMESTEP, FakeTimer()), 75, 1 / 75) - 60) <= 1


@pytest.mark.parametrize("speed", SPEEDS)
def test_each_speed(speed):
    clock = SimClock(TIMESTEP, FakeTimer())
    clock.speed = speed
    assert abs(steps_after(clock, 600, 1 / 60) - 600 * speed) <= 1


def test_slow_motion_moves_evenly():
    clock = SimClock(TIMESTEP, FakeTimer())
    clock.speed = 1 / 4
    seen = []
    for _ in range(4):
        count = steps_after(clock, 1, 1 / 60)
        seen.append((clock.part, count))
    assert seen == [(0.25, 0), (0.5, 0), (0.75, 0), (0.0, 1)]


def test_long_frame_is_not_caught_up():
    clock = SimClock(TIMESTEP, FakeTimer())
    assert steps_after(clock, 1, 60.0) == 6
    assert steps_after(clock, 1, 1 / 60) == 1


def timed_steps(clock, timer, step_seconds):
    count = 0

    def step():
        nonlocal count
        count += 1
        timer.now += step_seconds

    clock.run(1 / 60, step)
    return count


def test_steps_stop_after_12_ms():
    timer = FakeTimer()
    clock = SimClock(TIMESTEP, timer)
    clock.speed = 16.0
    assert timed_steps(clock, timer, 0.005) == 3
    assert timed_steps(clock, timer, 0.005) == 3


def test_a_due_step_always_runs():
    timer = FakeTimer()
    clock = SimClock(TIMESTEP, timer)
    assert timed_steps(clock, timer, 1.0) == 1


def test_kept_up():
    timer = FakeTimer()
    clock = SimClock(TIMESTEP, timer)
    assert clock.take_kept_up() == 1.0
    clock.speed = 16.0
    timed_steps(clock, timer, 0.005)
    assert clock.take_kept_up() == 3 / 16
    assert clock.take_kept_up() == 1.0


def test_kept_up_counts_time_above_the_frame_limit():
    clock = SimClock(TIMESTEP, FakeTimer())
    steps_after(clock, 1, 0.2)
    assert clock.take_kept_up() == pytest.approx(0.5)


def test_show_exact():
    clock = SimClock(TIMESTEP, FakeTimer())
    assert clock.part == 0.0
    clock.show_exact()
    assert clock.part == 1.0
    clock.speed = 1 / 16
    assert steps_after(clock, 1, 1 / 60) == 1
    assert clock.part == pytest.approx(1 / 16)


def test_default_speed():
    assert SimClock(TIMESTEP, FakeTimer()).speed == DEFAULT_SPEED


def test_unknown_speed():
    with pytest.raises(ValueError):
        SimClock(TIMESTEP, FakeTimer()).speed = 3.0


def test_format_speed():
    names = ["1/16x", "1/8x", "1/4x", "1/2x", "1x", "2x", "4x", "8x", "16x"]
    assert [format_speed(s) for s in SPEEDS] == names
    assert format_speed(9.3) == "9.3x"


def test_no_kivy():
    code = "import sys, physics_sim.speeds; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _final_state(dims, speed):
    engine = NumpyPhysicsEngine(bounds=(10.0,) * dims)
    engine.add_force(LinearGravityForce(acceleration=np.array([0.0, -9.81, 0.0][:dims])))
    engine.add_entity(
        Ball(
            position=np.array([4.0, 5.0, 5.0][:dims]),
            velocity=np.array([1.0, 0.0, 0.0][:dims]),
            angular_velocity=np.array([1.0, 2.0, 3.0][:dims]) if dims == 3 else 2.0,
            radius=0.5,
            entity_id="a",
        )
    )
    engine.add_entity(
        Ball(
            position=np.array([6.0, 5.1, 5.0][:dims]),
            velocity=np.array([-1.0, 0.0, 0.0][:dims]),
            angular_velocity=np.array([-1.0, 0.5, 2.0][:dims]) if dims == 3 else -1.0,
            radius=0.5,
            entity_id="b",
        )
    )
    engine.add_entity(
        CircleObstacle(position=(5.0,) * dims, radius=0.5, entity_id="o")
        if dims == 2
        else _sphere_obstacle()
    )
    clock = SimClock(TIMESTEP, FakeTimer())
    clock.speed = speed
    done = 0

    def step():
        nonlocal done
        if done < 120:
            engine.step(TIMESTEP)
            done += 1

    while done < 120:
        clock.run(1 / 60, step)
    states = engine.get_ball_states()
    return states.positions, states.orientations


def _sphere_obstacle():
    from physics_sim import RectangleObstacle

    return RectangleObstacle(position=(5.0,) * 3, width=1.0, height=1.0, depth=1.0, entity_id="o")


@pytest.mark.parametrize("dims", [2, 3])
def test_speed_does_not_change_physics(dims):
    reference = _final_state(dims, 1.0)
    for speed in (1 / 16, 16.0):
        positions, orientations = _final_state(dims, speed)
        assert np.array_equal(positions, reference[0])
        assert np.array_equal(orientations, reference[1])
