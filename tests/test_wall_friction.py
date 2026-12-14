"""Walls slow down and spin balls, unless it is switched off in the config."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physics_sim import Ball, LinearGravityForce, NumpyPhysicsEngine, SimulationConfig

BOUNDS = (20.0, 16.0, 12.0)
MIDDLE = (10.0, 8.0, 6.0)
RADIUS = 0.5
DT = 0.01
WALLS = [(d, axis, side) for d in (2, 3) for axis in range(d) for side in (-1, 1)]


def _hit(dims, axis, side, slide=3.0, speed=5.0, spin=None, engine=None, **ball):
    """A ball that hits one wall in a single step while sliding along it."""
    engine = engine or NumpyPhysicsEngine(BOUNDS[:dims])
    position = np.array(MIDDLE[:dims])
    position[axis] = RADIUS + 0.01 if side < 0 else BOUNDS[axis] - RADIUS - 0.01
    velocity = np.zeros(dims)
    velocity[axis] = side * speed
    velocity[(axis + 1) % dims] = slide
    settings = {"restitution": 0.8, "friction_coefficient": 0.05, "enable_rotation": False} | ball
    if spin is not None:
        settings["angular_velocity"] = spin
    engine.add_entity(Ball(position, velocity, radius=RADIUS, entity_id="b", **settings))
    engine.step(DT)
    return engine.get_entity_for_editing("b")


def _contact_velocity(ball, axis, side):
    """How fast the point of the ball that touches the wall moves."""
    arm = np.zeros(3)
    arm[axis] = side * RADIUS
    velocity = np.append(ball.velocity, np.zeros(3 - len(ball.velocity)))
    flat = len(ball.velocity) == 2
    omega = np.array([0.0, 0.0, ball.angular_velocity]) if flat else ball.angular_velocity
    contact = velocity + np.cross(omega, arm)
    contact[axis] = 0.0
    return contact


@pytest.mark.parametrize("dims, axis, side", WALLS)
@pytest.mark.parametrize("rotation", (False, True))
def test_every_wall_slows_sliding_by_friction_times_impulse(dims, axis, side, rotation):
    ball = _hit(dims, axis, side, enable_rotation=rotation)
    # 0.05 * (1 + 0.8) * 5
    assert ball.velocity[(axis + 1) % dims] == pytest.approx(3.0 - 0.45)
    assert ball.velocity[axis] == pytest.approx(-side * 4.0)


@pytest.mark.parametrize("dims, axis, side", WALLS)
def test_spin_is_the_torque_of_the_friction(dims, axis, side):
    ball = _hit(dims, axis, side, enable_rotation=True)
    arm, change = np.zeros(3), np.zeros(3)
    arm[axis], change[(axis + 1) % dims] = side * RADIUS, -0.45
    expected = np.cross(arm, change) / (0.4 * RADIUS**2)
    if dims == 2:
        assert ball.angular_velocity == pytest.approx(expected[2])
    else:
        assert ball.angular_velocity == pytest.approx(expected)


@pytest.mark.parametrize("dims, axis, side", WALLS)
def test_strong_friction_makes_rotating_balls_roll(dims, axis, side):
    ball = _hit(dims, axis, side, enable_rotation=True, friction_coefficient=1.0)
    assert _contact_velocity(ball, axis, side) == pytest.approx(np.zeros(3), abs=1e-9)
    # A solid ball that starts rolling keeps 5/7 of its speed
    assert ball.velocity[(axis + 1) % dims] == pytest.approx(3.0 * 5 / 7)


@pytest.mark.parametrize("dims", (2, 3))
def test_strong_friction_stops_other_balls_but_never_turns_them_around(dims):
    ball = _hit(dims, 1, -1, friction_coefficient=1.0)
    assert np.delete(ball.velocity, 1) == pytest.approx(np.zeros(dims - 1), abs=1e-9)
    assert np.all(np.asarray(ball.angular_velocity) == 0.0)


@pytest.mark.parametrize("dims", (2, 3))
def test_spin_of_a_ball_without_sliding_moves_it(dims):
    spin = -10.0 if dims == 2 else np.array([0.0, 0.0, -10.0])
    ball = _hit(dims, 1, -1, slide=0.0, spin=spin, enable_rotation=True)
    assert ball.velocity[0] > 0.0
    assert abs(np.sum(ball.angular_velocity)) < 10.0


@pytest.mark.parametrize("dims", (2, 3))
@pytest.mark.parametrize(
    "settings", ({"wall_friction": False}, {"friction_enabled": False}), ids=str
)
def test_switched_off(dims, settings):
    engine = NumpyPhysicsEngine(BOUNDS[:dims], **settings)
    ball = _hit(dims, 1, -1, engine=engine, enable_rotation=True, friction_coefficient=1.0)
    assert ball.velocity[1] == pytest.approx(4.0)
    assert ball.velocity[2 % dims] == pytest.approx(3.0)
    assert np.all(np.asarray(ball.angular_velocity) == 0.0)


@pytest.mark.parametrize("dims", (2, 3))
def test_balls_without_friction_are_not_slowed(dims):
    ball = _hit(dims, 1, -1, enable_rotation=True, friction_coefficient=0.0)
    assert ball.velocity[2 % dims] == pytest.approx(3.0)


@pytest.mark.parametrize("dims", (2, 3))
@pytest.mark.parametrize("rotation, rolls", ((True, True), (False, False)))
def test_ball_on_the_floor_rolls_on_or_stops(dims, rotation, rolls):
    engine = NumpyPhysicsEngine((200.0, *BOUNDS[1:dims]))
    engine.add_force(LinearGravityForce())
    position = np.array(MIDDLE[:dims])
    position[-1] = RADIUS
    velocity = np.zeros(dims)
    velocity[0] = 3.0
    engine.add_entity(
        Ball(position, velocity, radius=RADIUS, restitution=0.5, friction_coefficient=0.3,
             enable_rotation=rotation, entity_id="b")
    )  # fmt: skip
    for _ in range(1000):
        engine.step(DT)
    ball = engine.get_entity_for_editing("b")
    assert ball.velocity[0] == pytest.approx(3.0 * 5 / 7 if rolls else 0.0, abs=1e-6)


@pytest.mark.parametrize("dims", (2, 3))
def test_walls_never_add_energy(dims):
    rng = np.random.default_rng(dims)
    engine = NumpyPhysicsEngine((4.0, 4.0, 4.0)[:dims])
    spin = 30.0 if dims == 2 else rng.normal(0, 20, 3)
    engine.add_entity(
        Ball(np.full(dims, 2.0), rng.normal(0, 8, dims), radius=RADIUS, restitution=1.0,
             friction_coefficient=0.4, enable_rotation=True, angular_velocity=spin)
    )  # fmt: skip
    energies = [engine.get_energies()["kinetic"]]
    for _ in range(2000):
        engine.step(DT)
        energies.append(engine.get_energies()["kinetic"])
    assert np.all(np.diff(energies) <= 1e-9 * energies[0])
    assert energies[-1] < energies[0]


# ------------------------------------------------------------------ settings
def test_on_by_default():
    assert SimulationConfig().wall_friction is True
    assert SimulationConfig.from_screen_size(1600, 900).wall_friction is True
    assert NumpyPhysicsEngine(BOUNDS[:2]).wall_friction is True


@pytest.mark.parametrize("wall_friction", (True, False))
def test_new_engines_keep_the_setting(wall_friction):
    engine = NumpyPhysicsEngine(BOUNDS[:2], wall_friction=wall_friction)
    assert engine.create_empty(BOUNDS).wall_friction is wall_friction


# In its own process, because main.py needs Kivy
APP_SCRIPT = """
import sys
import main

wall_friction = sys.argv[1] == "True"
engines = []

class FakeSimulator:
    def __init__(self, config, engine):
        engines.append(engine)

    def run(self):
        pass

class Config(main.SimulationConfig):
    @classmethod
    def from_screen_size(cls, width, height):
        return cls(wall_friction=wall_friction)

main.SimulationConfig = Config
main.Simulator = FakeSimulator
main.main()
assert [engine.wall_friction for engine in engines] == [wall_friction]
"""


@pytest.mark.parametrize("wall_friction", (True, False))
def test_app_uses_the_config(wall_friction):
    result = subprocess.run(
        [sys.executable, "-c", APP_SCRIPT, str(wall_friction)],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
