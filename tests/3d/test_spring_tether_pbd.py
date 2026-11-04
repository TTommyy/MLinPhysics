"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins SpringTetherPBDForce (§5.4.5) in BOTH dimensions:
- 2D twins pass against the current engine TODAY (back-compat pins);
- 3D twins are red until the 3D implementation lands (§8).

§5.4.5: linear spring force F = −k·(p − c) (rest_length NOT used in the force)
plus a hard PBD projection onto the rest_length sphere (2D: circle) around c:
p' = c + û·rest_length, followed by the §5.1.3 velocity recompute
v = (p' − p_start)/dt. Probe-frozen 2D values (dt=0.1, m=1, k=5, rest=2,
c=(5,5)) — the recompute reference is the STEP-START position (v=(7−6)/0.1=10,
not (7−5.95)/0.1=10.5), i.e. the projection fully overrides the integrated
velocity; the spring force itself is observable via applied_forces:
    snap  d=1: ball (6,5) → F=(−5,0),  p'=(7,5), v=(10,0)
    pull  d=4: ball (9,5) → F=(−20,0), p'=(7,5), v=(−20,0)
    shell d=2: ball (7,5) → F=(−10,0), p'=(7,5), v=(0,0)
F is nonzero at rest length — a zero-rest-length spring; the tether
constraint, not the force, defines the shell. 3D twins: same values with z=5.
"""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import SpringTetherPBDForce

BOUNDS_2D = (10.0, 10.0)
BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12
REST_LENGTH = 2.0


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(entity_id: str, position, velocity=None) -> Ball:
    dims = len(position)
    vel = (0.0,) * dims if velocity is None else velocity
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(vel, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def _spring_force_2d() -> SpringTetherPBDForce:
    return SpringTetherPBDForce(center=(5.0, 5.0), spring_k=5.0, rest_length=REST_LENGTH)


def _spring_force_3d() -> SpringTetherPBDForce:
    return SpringTetherPBDForce(
        center=(5.0, 5.0, 5.0), spring_k=5.0, rest_length=REST_LENGTH
    )


def test_spring_snaps_ball_inside_rest_length_onto_shell_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(_spring_force_2d())
    engine.add_entity(_make_ball("b", position=(6.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    spring = state["applied_forces"][0]
    assert spring["name"] == "SpringTetherPBD"
    # Spring force toward the center: F = −k(p−c) = −5·(1,0).
    np.testing.assert_allclose(spring["vector"], (-5.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(spring["magnitude"], 5.0, rtol=RTOL, atol=ATOL)
    # Integration then projection: the ball lands exactly on the rest circle.
    np.testing.assert_allclose(state["position"], (7.0, 5.0), rtol=RTOL, atol=ATOL)
    # Velocity recompute vs the STEP-START position: (7−6)/0.1.
    np.testing.assert_allclose(state["velocity"], (10.0, 0.0), rtol=RTOL, atol=ATOL)


def test_spring_snaps_ball_inside_rest_length_onto_shell_3d() -> None:
    """§5.4.5 concrete 3D case — F=(−5,0,0), p'=(7,5,5), v=(10,0,0); red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(_spring_force_3d())
    engine.add_entity(_make_ball("b", position=(6.0, 5.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    spring = state["applied_forces"][0]
    assert spring["name"] == "SpringTetherPBD"
    np.testing.assert_allclose(spring["vector"], (-5.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(spring["magnitude"], 5.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (7.0, 5.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (10.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)


def test_spring_pulls_ball_beyond_rest_length_back_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(_spring_force_2d())
    engine.add_entity(_make_ball("b", position=(9.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    spring = state["applied_forces"][0]
    assert spring["name"] == "SpringTetherPBD"
    # F = −k(p−c) = −5·(4, 0).
    np.testing.assert_allclose(spring["vector"], (-20.0, 0.0), rtol=RTOL, atol=ATOL)
    # Projection lands the ball on the shell at distance 2: (7, 5).
    np.testing.assert_allclose(state["position"], (7.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (-20.0, 0.0), rtol=RTOL, atol=ATOL)


def test_spring_pulls_ball_beyond_rest_length_back_3d() -> None:
    """3D twin — pulled onto the same shell point (7,5,5); red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(_spring_force_3d())
    engine.add_entity(_make_ball("b", position=(9.0, 5.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    spring = state["applied_forces"][0]
    np.testing.assert_allclose(spring["vector"], (-20.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (7.0, 5.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (-20.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)


def test_ball_on_rest_shell_stays_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(_spring_force_2d())
    engine.add_entity(_make_ball("b", position=(7.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    spring = state["applied_forces"][0]
    # Zero-rest-length spring: the force is nonzero even at rest length.
    np.testing.assert_allclose(spring["vector"], (-10.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(spring["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
    # The projection puts the ball back exactly where it started; v = 0.
    np.testing.assert_allclose(state["position"], (7.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (0.0, 0.0), rtol=RTOL, atol=ATOL)


def test_ball_on_rest_shell_stays_3d() -> None:
    """3D twin — F=(−10,0,0) at rest length, ball unmoved, v=0; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(_spring_force_3d())
    engine.add_entity(_make_ball("b", position=(7.0, 5.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    spring = state["applied_forces"][0]
    np.testing.assert_allclose(spring["vector"], (-10.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(spring["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (7.0, 5.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (0.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)


def test_ball_orbits_staying_on_rest_circle_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(_spring_force_2d())
    engine.add_entity(_make_ball("b", position=(7.0, 5.0), velocity=(0.0, 3.0)))

    for _ in range(10):
        engine.step(DT)
        state = _state_of(engine, "b")
        # Each step starts on the circle, so |F| = k * rest_length = 10 exactly.
        spring = state["applied_forces"][0]
        np.testing.assert_allclose(spring["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
        # ... and the ball stays exactly on the rest circle after every step.
        p = np.asarray(state["position"], dtype=np.float64)
        np.testing.assert_allclose(
            np.hypot(p[0] - 5.0, p[1] - 5.0), REST_LENGTH, rtol=RTOL, atol=ATOL
        )
        # Sane speed band (probe: 3.13–3.76 across 10 steps).
        assert 3.0 <= state["speed"] <= 4.0


def test_ball_orbits_staying_on_rest_sphere_3d() -> None:
    """3D twin — tangential v=(0,3,0) in the z=5 plane; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(_spring_force_3d())
    engine.add_entity(_make_ball("b", position=(7.0, 5.0, 5.0), velocity=(0.0, 3.0, 0.0)))

    center = np.array([5.0, 5.0, 5.0])
    for _ in range(10):
        engine.step(DT)
        state = _state_of(engine, "b")
        spring = state["applied_forces"][0]
        np.testing.assert_allclose(spring["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
        p = np.asarray(state["position"], dtype=np.float64)
        np.testing.assert_allclose(
            np.linalg.norm(p - center), REST_LENGTH, rtol=RTOL, atol=ATOL
        )
        assert 3.0 <= state["speed"] <= 4.0


def test_spring_default_2d_center_fails_fast_on_3d_engine() -> None:
    """§5.4.0: default 2D center [10,5] accepted by add_force; the first step() raises."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(SpringTetherPBDForce())
    engine.add_entity(_make_ball("b", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
