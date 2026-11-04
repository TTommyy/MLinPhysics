"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals; state is read via public API only
  (`get_inventory_data`, `get_energies`).
- Analytic expectations use the semi-implicit Euler pipeline frozen in §5.1.3.

Cases (ExplosionImpulseForce in 3D, §5.4.4):
1. Radial push away from the center — spec concrete case:
   c=(5,5,5), peak=10, duration=1.0, falloff=1, first step dt=0.1 -> t=0.1 (factor 0.9):
     ball at (5,5,6),  r=1  -> F = (0, 0, 90);        v1=(0,0,9), p1=(5,5,6.9)
     ball at (6,6,6), r=√3 -> F = (90/√3)·(1,1,1)/√3 = (30, 30, 30)
   Explosion contributes zero potential energy (§5.4.9).
2. Distance falloff (falloff=1): balls at r=1 and r=2 feel |F| in ratio 2:1,
   each along its own radial direction.
3. Time decay then silence (falloff=0, so |F| = peak·(1-t/duration)/dt exactly):
   magnitudes 90, 80, ..., 10, 0 across the window, then exactly zero force and
   the ball coasts at constant velocity.
4. Fail-fast dimension rule (§5.4.0): default 2D center [10, 5] accepted by
   add_force, but the first step() raises ValueError.
"""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import ExplosionImpulseForce

BOUNDS_3D = (10.0, 10.0, 10.0)
BIG_BOUNDS_3D = (100.0, 100.0, 100.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

CENTER = np.array([5.0, 5.0, 5.0])


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(entity_id: str, position) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.zeros(3),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def test_explosion_pushes_balls_radially_away_from_center() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        ExplosionImpulseForce(
            center=CENTER, peak_impulse=10.0, duration=1.0, falloff=1.0
        )
    )
    engine.add_entity(_make_ball("axis", position=(5.0, 5.0, 6.0)))
    engine.add_entity(_make_ball("diagonal", position=(6.0, 6.0, 6.0)))

    # Live energies before any step: both balls at rest, explosion adds no PE.
    energies = engine.get_energies()
    np.testing.assert_allclose(energies["kinetic"], 0.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["potential"], 0.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["total"], 0.0, rtol=RTOL, atol=ATOL)

    engine.step(DT)

    # Ball on the +z axis, r=1: F = peak*(1-t/dur)/dt / r * u = 10*0.9/0.1 * (0,0,1).
    axis = _state_of(engine, "axis")
    assert len(axis["applied_forces"]) == 1, axis["applied_forces"]
    explosion = axis["applied_forces"][0]
    assert explosion["name"] == "Explosion"
    np.testing.assert_allclose(
        explosion["vector"], (0.0, 0.0, 90.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(explosion["magnitude"], 90.0, rtol=RTOL, atol=ATOL)

    # m=1 -> a = F; semi-implicit Euler: v1 = a*dt = (0,0,9), p1 = p0 + v1*dt.
    np.testing.assert_allclose(axis["velocity"], (0.0, 0.0, 9.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(axis["position"], (5.0, 5.0, 6.9), rtol=RTOL, atol=ATOL)

    # Off-axis ball at r=sqrt(3): F = (90/sqrt(3)) * (1,1,1)/sqrt(3) = (30,30,30).
    diagonal = _state_of(engine, "diagonal")
    off_axis = diagonal["applied_forces"][0]
    np.testing.assert_allclose(
        off_axis["vector"], (30.0, 30.0, 30.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        off_axis["magnitude"], 90.0 / np.sqrt(3.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        diagonal["velocity"], (3.0, 3.0, 3.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        diagonal["position"], (6.3, 6.3, 6.3), rtol=RTOL, atol=ATOL
    )


def test_explosion_falls_off_with_distance() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        ExplosionImpulseForce(
            center=CENTER, peak_impulse=10.0, duration=1.0, falloff=1.0
        )
    )
    # Two balls in different radial directions so they never interact:
    # "near" at r=1 (+z axis), "far" at r=2 (+x axis).
    engine.add_entity(_make_ball("near", position=(5.0, 5.0, 6.0)))
    engine.add_entity(_make_ball("far", position=(7.0, 5.0, 5.0)))

    engine.step(DT)

    near = _state_of(engine, "near")
    far = _state_of(engine, "far")

    # falloff=1: |F| = peak*(1-t/dur)/dt / r -> 90 at r=1, 45 at r=2 (ratio 2:1).
    np.testing.assert_allclose(
        near["applied_forces"][0]["vector"], (0.0, 0.0, 90.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        far["applied_forces"][0]["vector"], (45.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    assert far["applied_forces"][0]["magnitude"] < near["applied_forces"][0]["magnitude"]


def test_explosion_decays_over_time_then_goes_silent() -> None:
    engine = NumpyPhysicsEngine(bounds=BIG_BOUNDS_3D)
    # falloff=0 -> distance-independent, so |F| = peak*(1-t/duration)/dt exactly.
    engine.add_force(
        ExplosionImpulseForce(
            center=CENTER, peak_impulse=10.0, duration=1.0, falloff=0.0
        )
    )
    engine.add_entity(_make_ball("blast", position=(5.0, 5.0, 6.0)))

    # Ten dt=0.1 steps span the whole duration: t = 0.1 .. 1.0.
    expected_magnitudes = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0, 0.0]
    observed = []
    for _ in range(10):
        engine.step(DT)
        applied = _state_of(engine, "blast")["applied_forces"][0]
        assert applied["name"] == "Explosion"
        observed.append(applied["magnitude"])
    np.testing.assert_allclose(observed, expected_magnitudes, rtol=RTOL, atol=ATOL)

    # Beyond the duration the force is exactly zero (bit-exact, §5.4.4).
    for _ in range(2):
        engine.step(DT)
        applied = _state_of(engine, "blast")["applied_forces"][0]
        np.testing.assert_array_equal(
            np.asarray(applied["vector"]), [0.0, 0.0, 0.0]
        )

    # With the explosion spent, the ball coasts: velocity stops changing.
    v_after_silence = np.asarray(_state_of(engine, "blast")["velocity"], dtype=np.float64)
    engine.step(DT)
    v_coasting = np.asarray(_state_of(engine, "blast")["velocity"], dtype=np.float64)
    np.testing.assert_allclose(v_coasting, v_after_silence, rtol=RTOL, atol=1e-9)
    assert np.linalg.norm(v_coasting) > 0.0, "ball should still be moving after the blast"


def test_2d_center_fails_fast_in_3d_engine() -> None:
    """Default 2D center [10, 5] must not run silently in a 3D engine (§5.4.0)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    two_d_center = ExplosionImpulseForce()  # default center = [10.0, 5.0]

    # Registration itself must not raise; the rejection happens at apply time.
    engine.add_force(two_d_center)

    engine.add_entity(_make_ball("probe", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
