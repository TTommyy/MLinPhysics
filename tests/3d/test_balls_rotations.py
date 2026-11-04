"""3D engine behavior tests — black-box, written from task.md BEFORE implementation.

This file pins OPTIONAL BALL ROTATION (2D and 3D):

- Every ball takes optional `enable_rotation: bool` (default False) and
  `angular_velocity` (scalar in 2D, length-3 rotation vector in 3D).
  Dimension mismatch is a construction-time ValueError (never pad/truncate).
- While `enable_rotation` is False the ball must behave EXACTLY as today
  (bit-identical state), and never spin.
- A ball has `orientation`: it integrates `orientation += angular_velocity * dt`
  each step. In 2D this is a scalar angle; in 3D a rotation vector. Per the
  global "Data Export: d-tuples" rule orientation/angular_velocity are exported
  as scalars in 2D and 3-tuples in 3D.
- Solid-sphere inertia I = 2/5 * m * r^2.
- Collisions apply TANGENTIAL (friction) impulses: the contact-point slip
  velocity is driven toward zero (rolling), Coulomb-capped by the friction
  coefficients — the standard rigid-contact model. Free flight applies no
  torque, so angular_velocity is constant when nothing is touched. World
  boundaries are not "collisions": they only reflect the normal component and
  leave angular state alone.

The 2D twins of the *disabled* path pass today; every rotation test is red
today (the kwargs/attributes do not exist yet).
"""

import numpy as np
import pytest

from physics_sim import (
    Ball,
    LinearGravityForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
)

BOUNDS_2D = (20.0, 20.0)
BOUNDS_3D = (20.0, 20.0, 20.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

# Exact analytic tangential-impact values (derivation in the tests below).
# 2D wall at x=4.5 (box spanning y in [5,15]); incoming v=(3,3), e=0, mu=1.
# Normal impulse jn = (1+e)|vx| = 3; slip is small enough that the rolling
# (slip-killing) tangential impulse J = 2m/7 * u applies, u = |(0,3)| = 3:
#   v'_tangential = 3 - 2/7*3 = 15/7
#   omega' = -(r * J)/I = -(0.5 * 6/7)/0.1 = -30/7
WALL_VT = 15.0 / 7.0
WALL_OMEGA = -30.0 / 7.0


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _rock(entity_id: str, position, velocity, dimension: int, **kwargs) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=0.0,
        friction_coefficient=1.0,
        entity_id=entity_id,
        **kwargs,
    )


def _wall_scene_2d(**ball_kwargs) -> NumpyPhysicsEngine:
    """Ball overlapping a tall frictional box's left face, moving (+x,+y)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        RectangleObstacle(
            position=(5.0, 10.0),
            width=1.0,
            height=10.0,
            friction_coefficient=1.0,
            entity_id="r",
        )
    )
    engine.add_entity(
        _rock("b", (4.01, 10.0), (3.0, 3.0), 2, **ball_kwargs)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))
    return engine


def _wall_scene_3d(**ball_kwargs) -> NumpyPhysicsEngine:
    """3D twin: ball overlapping the box's x=4.5 face, moving (+x,+y)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        RectangleObstacle(
            position=(5.0, 10.0, 10.0),
            width=1.0,
            height=10.0,
            depth=10.0,
            friction_coefficient=1.0,
            entity_id="r",
        )
    )
    engine.add_entity(
        _rock("b", (4.01, 10.0, 10.0), (3.0, 3.0, 0.0), 3, **ball_kwargs)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(3)))
    return engine


# ---------------------------------------------------------------------------
# Off-by-default: the disabled path must be untouched
# ---------------------------------------------------------------------------


def test_disabled_rotation_is_bit_identical_to_default_2d() -> None:
    baseline = _wall_scene_2d()
    explicit = _wall_scene_2d(enable_rotation=False, angular_velocity=0.0)
    for _ in range(4):
        baseline.step(DT)
        explicit.step(DT)

    b = _state_of(baseline, "b")
    x = _state_of(explicit, "b")
    # Tuple equality of float64 is exact -> bit-identical trajectories.
    assert b["position"] == x["position"]
    assert b["velocity"] == x["velocity"]
    assert b["acceleration"] == x["acceleration"]


def test_disabled_rotation_is_bit_identical_to_default_3d() -> None:
    baseline = _wall_scene_3d()
    explicit = _wall_scene_3d(
        enable_rotation=False, angular_velocity=np.zeros(3)
    )
    for _ in range(4):
        baseline.step(DT)
        explicit.step(DT)

    b = _state_of(baseline, "b")
    x = _state_of(explicit, "b")
    assert b["position"] == x["position"]
    assert b["velocity"] == x["velocity"]


def test_disabled_rotation_never_spins_on_impact_2d() -> None:
    engine = _wall_scene_2d(enable_rotation=False)
    engine.step(DT)
    state = _state_of(engine, "b")
    assert float(state["angular_velocity"]) == 0.0
    assert float(state["orientation"]) == 0.0


# ---------------------------------------------------------------------------
# Constructor validation of angular_velocity dimensions
# ---------------------------------------------------------------------------


def test_ball_ctor_rejects_wrong_angular_velocity_2d() -> None:
    for bad in (
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0]),
        [1.0, 2.0],
    ):
        with pytest.raises(ValueError):
            Ball(
                position=np.array([1.0, 1.0]),
                velocity=np.array([0.0, 0.0]),
                angular_velocity=bad,
            )


def test_ball_ctor_accepts_scalar_angular_velocity_2d() -> None:
    ball = Ball(
        position=np.array([1.0, 1.0]),
        velocity=np.array([0.0, 0.0]),
        enable_rotation=True,
        angular_velocity=2.5,
    )
    assert ball.enable_rotation is True
    assert float(ball.angular_velocity) == 2.5


def test_ball_ctor_rejects_wrong_angular_velocity_3d() -> None:
    for bad in (
        2.5,
        np.array([1.0, 2.0]),
        [1.0, 2.0],
        np.array([1.0, 2.0, 3.0, 4.0]),
    ):
        with pytest.raises(ValueError):
            Ball(
                position=np.array([1.0, 1.0, 1.0]),
                velocity=np.array([0.0, 0.0, 0.0]),
                angular_velocity=bad,
            )


def test_ball_ctor_accepts_3_vector_angular_velocity_3d() -> None:
    ball = Ball(
        position=np.array([1.0, 1.0, 1.0]),
        velocity=np.array([0.0, 0.0, 0.0]),
        enable_rotation=True,
        angular_velocity=np.array([1.0, 2.0, 3.0]),
    )
    assert ball.enable_rotation is True
    np.testing.assert_allclose(ball.angular_velocity, (1.0, 2.0, 3.0), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Free flight: no torque, orientation integrates omega*dt
# ---------------------------------------------------------------------------


def test_free_flight_spin_constant_and_orientation_integrates_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        _rock("b", (10.0, 10.0), (1.0, 0.0), 2, enable_rotation=True, angular_velocity=2.0)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))

    for _ in range(5):
        engine.step(DT)

    state = _state_of(engine, "b")
    # No torque in free flight -> omega unchanged.
    assert float(state["angular_velocity"]) == pytest.approx(2.0, rel=RTOL, abs=ATOL)
    # orientation += omega*dt, five times.
    assert float(state["orientation"]) == pytest.approx(5 * 2.0 * DT, rel=RTOL, abs=1e-9)
    # Spin does not perturb the linear trajectory.
    np.testing.assert_allclose(state["velocity"], (1.0, 0.0), rtol=RTOL, atol=ATOL)


def test_free_flight_spin_constant_and_orientation_integrates_3d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        _rock(
            "b",
            (10.0, 10.0, 10.0),
            (1.0, 0.0, 0.0),
            3,
            enable_rotation=True,
            angular_velocity=np.array([1.0, 2.0, 3.0]),
        )
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(3)))

    for _ in range(5):
        engine.step(DT)

    state = _state_of(engine, "b")
    np.testing.assert_allclose(
        state["angular_velocity"], (1.0, 2.0, 3.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        state["orientation"],
        np.array([1.0, 2.0, 3.0]) * (5 * DT),
        rtol=RTOL,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# Data export + editing round-trip
# ---------------------------------------------------------------------------


def test_ball_export_includes_rotation_fields_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        _rock("b", (10.0, 10.0), (0.0, 0.0), 2, enable_rotation=True, angular_velocity=2.0)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))
    engine.step(DT)

    inv = _state_of(engine, "b")
    for key in ("enable_rotation", "angular_velocity", "orientation"):
        assert key in inv
    assert inv["enable_rotation"] is True
    # 2D: scalar omega / scalar angle.
    assert float(inv["angular_velocity"]) == pytest.approx(2.0, rel=RTOL, abs=ATOL)
    assert float(inv["orientation"]) == pytest.approx(2.0 * DT, rel=RTOL, abs=1e-9)

    render = {entry["id"]: entry for entry in engine.get_render_data()}
    for key in ("enable_rotation", "angular_velocity", "orientation"):
        assert key in render["b"]


def test_ball_export_includes_rotation_fields_3d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        _rock(
            "b",
            (10.0, 10.0, 10.0),
            (0.0, 0.0, 0.0),
            3,
            enable_rotation=True,
            angular_velocity=np.array([1.0, 2.0, 3.0]),
        )
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(3)))
    engine.step(DT)

    inv = _state_of(engine, "b")
    assert inv["enable_rotation"] is True
    # 3D: 3-tuples per the d-tuple export rule.
    assert isinstance(inv["angular_velocity"], tuple) and len(inv["angular_velocity"]) == 3
    assert isinstance(inv["orientation"], tuple) and len(inv["orientation"]) == 3
    np.testing.assert_allclose(
        inv["angular_velocity"], (1.0, 2.0, 3.0), rtol=RTOL, atol=ATOL
    )

    render = {entry["id"]: entry for entry in engine.get_render_data()}
    for key in ("enable_rotation", "angular_velocity", "orientation"):
        assert key in render["b"]
    assert len(render["b"]["orientation"]) == 3


def test_ball_rotation_editing_round_trip_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        _rock("b", (10.0, 10.0), (0.0, 0.0), 2, enable_rotation=True, angular_velocity=1.0)
    )
    obj = engine.get_entity_for_editing("b")
    assert obj.enable_rotation is True
    assert float(obj.angular_velocity) == 1.0

    obj.angular_velocity = 3.0
    assert engine.update_entity_from_object(obj) is True
    assert float(_state_of(engine, "b")["angular_velocity"]) == pytest.approx(
        3.0, rel=RTOL, abs=ATOL
    )
    assert float(engine.get_entity_for_editing("b").angular_velocity) == pytest.approx(
        3.0, rel=RTOL, abs=ATOL
    )


def test_ball_rotation_editing_round_trip_3d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        _rock(
            "b",
            (10.0, 10.0, 10.0),
            (0.0, 0.0, 0.0),
            3,
            enable_rotation=True,
            angular_velocity=np.array([1.0, 0.0, 0.0]),
        )
    )
    obj = engine.get_entity_for_editing("b")
    assert obj.enable_rotation is True
    np.testing.assert_allclose(obj.angular_velocity, (1.0, 0.0, 0.0), rtol=RTOL, atol=ATOL)

    obj.angular_velocity = np.array([0.0, 0.0, 5.0])
    assert engine.update_entity_from_object(obj) is True
    np.testing.assert_allclose(
        _state_of(engine, "b")["angular_velocity"], (0.0, 0.0, 5.0), rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# Tangential impulses: slip is driven to rolling (Coulomb-capped)
# ---------------------------------------------------------------------------


def test_tangential_impulse_drives_slip_to_rolling_2d() -> None:
    """Ball strikes a frictional wall obliquely with no spin.

    Normal impulse jn = (1+e)|v.n| = 3 kills the x velocity. The tangential
    slip at the contact point is u = v_t = (0,3); the impulse needed to reach
    rolling is J = 2m/7 * u = 6/7 < mu*jn = 3 (cap not binding), so the ball
    leaves in pure rolling:
        v' = (0, 15/7),   omega' = -30/7   (I = 2/5 m r^2 = 0.1).
    """
    engine = _wall_scene_2d(enable_rotation=True)
    engine.step(DT)
    state = _state_of(engine, "b")

    np.testing.assert_allclose(state["velocity"], (0.0, WALL_VT), rtol=RTOL, atol=ATOL)
    assert float(state["angular_velocity"]) == pytest.approx(
        WALL_OMEGA, rel=RTOL, abs=ATOL
    )

    # Contact-point slip is zero -> rolling.
    v = np.asarray(state["velocity"])
    omega = float(state["angular_velocity"])
    r_c = np.array([0.5, 0.0])  # centre -> contact, = -r*n with n=(-1,0)
    slip = v + omega * np.array([-r_c[1], r_c[0]])  # omega_hat_z x r_c
    np.testing.assert_allclose(slip, (0.0, 0.0), atol=1e-9)


def test_tangential_impulse_drives_slip_to_rolling_3d() -> None:
    """3D twin: same wall, spin ends up about -z with the same magnitude."""
    engine = _wall_scene_3d(enable_rotation=True)
    engine.step(DT)
    state = _state_of(engine, "b")

    np.testing.assert_allclose(
        state["velocity"], (0.0, WALL_VT, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        state["angular_velocity"], (0.0, 0.0, WALL_OMEGA), rtol=RTOL, atol=ATOL
    )

    v = np.asarray(state["velocity"])
    omega = np.asarray(state["angular_velocity"])
    r_c = np.array([0.5, 0.0, 0.0])
    slip = v + np.cross(omega, r_c)
    np.testing.assert_allclose(slip, (0.0, 0.0, 0.0), atol=1e-9)


def test_disabled_and_enabled_rotation_differ_on_tangential_impact_2d() -> None:
    disabled = _wall_scene_2d(enable_rotation=False)
    enabled = _wall_scene_2d(enable_rotation=True)
    disabled.step(DT)
    enabled.step(DT)

    d = _state_of(disabled, "b")
    e = _state_of(enabled, "b")
    # Rotational friction redirects tangential energy into spin.
    assert not np.allclose(d["velocity"], e["velocity"], rtol=RTOL, atol=ATOL)
    assert float(d["angular_velocity"]) == 0.0
    assert abs(float(e["angular_velocity"])) > 0.0


def test_ball_ball_impact_induces_spin_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        _rock("a", (5.0, 5.0), (2.0, 1.0), 2, enable_rotation=True, angular_velocity=0.0)
    )
    engine.add_entity(
        _rock("b", (6.0, 5.3), (0.0, 0.0), 2, enable_rotation=True, angular_velocity=0.0)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))
    engine.step(DT)

    wa = float(_state_of(engine, "a")["angular_velocity"])
    wb = float(_state_of(engine, "b")["angular_velocity"])
    # An oblique ball-ball contact applies tangential impulses -> spin appears.
    assert abs(wa) > 0.0 or abs(wb) > 0.0


# ---------------------------------------------------------------------------
# Boundaries are not collisions: they must not touch angular state
# ---------------------------------------------------------------------------


def test_world_boundary_leaves_spin_unchanged_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_entity(
        Ball(
            position=np.array([9.8, 5.0]),
            velocity=np.array([5.0, 0.0]),
            radius=0.5,
            mass=1.0,
            restitution=1.0,
            enable_rotation=True,
            angular_velocity=2.0,
            entity_id="b",
        )
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))
    engine.step(DT)

    state = _state_of(engine, "b")
    assert float(state["angular_velocity"]) == pytest.approx(2.0, rel=RTOL, abs=ATOL)
    # The normal component was reflected (restitution 1) and spin was untouched.
    assert float(state["velocity"][0]) < 0.0


# ---------------------------------------------------------------------------
# dt guard must also freeze angular state
# ---------------------------------------------------------------------------


def test_dt_guard_freezes_angular_state_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        _rock("b", (10.0, 10.0), (1.0, 0.5), 2, enable_rotation=True, angular_velocity=2.0)
    )
    engine.add_force(LinearGravityForce(acceleration=np.zeros(2)))
    engine.step(DT)

    before = _state_of(engine, "b")
    snapshot = (
        before["position"],
        before["velocity"],
        float(before["angular_velocity"]),
        float(before["orientation"]),
    )
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        engine.step(bad)

    after = _state_of(engine, "b")
    assert after["position"] == snapshot[0]
    assert after["velocity"] == snapshot[1]
    assert float(after["angular_velocity"]) == snapshot[2]
    assert float(after["orientation"]) == snapshot[3]
