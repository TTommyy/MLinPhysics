"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals (`engine._positions` etc.); state is read via
  public API only (`get_inventory_data`, `get_energies`, `get_render_data`).
- Analytic expectations use the semi-implicit Euler pipeline frozen in §5.1.3:
  v1 = v0 + a*dt, then p1 = p0 + v1*dt.

Cases (LinearGravityForce in 3D):
1. Projectile — a single ball falls along -z while drifting in x/y.
   Expected values from §5.4.1 (F = m*g) and §5.1.3 (semi-implicit Euler):
       p0=(5,5,5), v0=(2,-1,3), g=(0,0,-9.81), dt=0.1
       -> v1=(2,-1,2.019), p1=(5.2,4.9,5.2019)
2. Fail-fast dimension rule (§5.4.0) — a 2D-configured gravity force is accepted by
   add_force, but the first step() raises ValueError (no silent 2D physics in a 3D engine).
3. Default direction + energies (§5.4.1/§5.7) — LinearGravityForce() with no args
   auto-resolves to (0,0,-9.81) in a 3D engine: F = m*g = (0,0,-19.62) for m=2,
   PE = -m*(a.p) = 98.1 at z=5, KE = 0.5*m*|v|^2; falling trades PE for KE.
"""

import numpy as np
import pytest

from physics_sim import Ball, LinearGravityForce, NumpyPhysicsEngine

BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def test_linear_gravity_pulls_ball_down_along_z_axis() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(LinearGravityForce(acceleration=np.array([0.0, 0.0, -9.81])))

    ball = Ball(
        position=np.array([5.0, 5.0, 5.0]),
        velocity=np.array([2.0, -1.0, 3.0]),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id="projectile",
    )
    engine.add_entity(ball)

    engine.step(DT)

    state = _state_of(engine, "projectile")

    # Force value: F = m * g with m = 1 -> (0, 0, -9.81), tracked per entity.
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    gravity = state["applied_forces"][0]
    assert gravity["name"] == "LinearGravityForce"
    np.testing.assert_allclose(
        gravity["vector"], (0.0, 0.0, -9.81), rtol=RTOL, atol=ATOL
    )

    # Semi-implicit Euler: v1 = v0 + g*dt, p1 = p0 + v1*dt.
    np.testing.assert_allclose(
        state["velocity"], (2.0, -1.0, 2.019), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        state["position"], (5.2, 4.9, 5.2019), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        state["acceleration"], (0.0, 0.0, -9.81), rtol=RTOL, atol=ATOL
    )

    # Run a few more steps: gravity only affects z; x/y keep drifting at constant
    # velocity (no drag, no boundary contact: ball stays well inside the box).
    for _ in range(5):
        engine.step(DT)

    state = _state_of(engine, "projectile")
    total_time = 6 * DT
    np.testing.assert_allclose(
        state["position"][0], 5.0 + 2.0 * total_time, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        state["position"][1], 5.0 - 1.0 * total_time, rtol=RTOL, atol=ATOL
    )
    assert state["position"][2] < 5.0, "ball should have fallen below start height"
    assert state["velocity"][2] < 0.0, "ball should be moving downward along -z"


def test_2d_gravity_force_fails_fast_in_3d_engine() -> None:
    """A 2D-configured force must not run silently in a 3D engine (§5.4.0).

    add_force performs no dimension check — forces are dimension-agnostic until
    applied. The mismatch surfaces as ValueError on the first step(): no silent
    padding, no silent 2D physics inside a 3D simulation.
    """
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    two_d_gravity = LinearGravityForce(acceleration=np.array([0.0, -9.81]))

    # Registration itself must not raise; the rejection happens at apply time.
    engine.add_force(two_d_gravity)

    engine.add_entity(
        Ball(
            position=np.array([5.0, 5.0, 5.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            radius=0.5,
            mass=1.0,
            restitution=1.0,
            entity_id="probe",
        )
    )

    with pytest.raises(ValueError):
        engine.step(DT)


def test_default_gravity_direction_and_energy_values() -> None:
    """§5.4.1 defaults + §5.7 energies, all from the live public state.

    LinearGravityForce() built with no explicit vector must auto-resolve per the
    engine dimension: in 3D gravity points along -z with magnitude 9.81 (never
    a 2D vector, never padding). Energies before any step (§5.4.1 concrete case):
        ball m=2 at z=5, |v| = 1
        KE  = 0.5 * m * |v|^2 = 1.0
        PE  = -m * (a . p)    = 2 * 9.81 * 5 = 98.1
        total = 99.1
    Then falling trades potential for kinetic energy (ball stays far from the
    floor, so boundaries never interfere).
    """
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(LinearGravityForce())  # no args -> auto-resolves per dimension

    engine.add_entity(
        Ball(
            position=np.array([5.0, 5.0, 5.0]),
            velocity=np.array([0.0, 0.0, -1.0]),
            radius=0.5,
            mass=2.0,
            restitution=1.0,
            entity_id="falling",
        )
    )

    energies = engine.get_energies()
    np.testing.assert_allclose(energies["kinetic"], 1.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["potential"], 98.1, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["total"], 99.1, rtol=RTOL, atol=ATOL)

    engine.step(DT)

    # §5.4.1 concrete case: F = m * g = (0, 0, -19.62) — pins the -z auto-default.
    state = _state_of(engine, "falling")
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    gravity = state["applied_forces"][0]
    assert gravity["name"] == "LinearGravityForce"
    np.testing.assert_allclose(
        gravity["vector"], (0.0, 0.0, -19.62), rtol=RTOL, atol=ATOL
    )

    # A few more steps of free fall: height (and thus PE) drops, speed (and thus
    # KE) grows. z stays well above the floor (z ~ 2.3 > 0.5), no boundary contact.
    for _ in range(5):
        engine.step(DT)

    after = engine.get_energies()
    assert after["potential"] < 98.1, "falling ball must lose potential energy"
    assert after["kinetic"] > 1.0, "falling ball must gain kinetic energy"
