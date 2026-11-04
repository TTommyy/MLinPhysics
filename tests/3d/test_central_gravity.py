"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals; state is read via public API only
  (`get_inventory_data`, `get_energies`).
- Analytic expectations use the semi-implicit Euler pipeline frozen in §5.1.3.

Cases (CentralGravityForce in 3D, §5.4.3):
1. Attraction toward the center — diagonal offset:
   c=(5,5,5), G=1, M=2, m=1, p0=(6,6,6), v0=0, dt=0.1, r^2=3
   -> F = (c-p) * (G*M*m / r^2) = (-2/3, -2/3, -2/3)
   -> v1 = F/m * dt = (-1/15, -1/15, -1/15), p1 = p0 + v1*dt
2. Inverse-square falloff — balls at r and 2r feel |F| in ratio 2:1
   (§5.4.3 concrete case: r=1 -> |F|=2, r=2 -> |F|=1).
3. Potential energy (§5.4.3 + §5.7): PE = -G*M*m/r; ball m=3 at r=3 -> PE=-2,
   plus KE = 0.5*m*|v|^2 from the same engine snapshot.
4. Fail-fast dimension rule (§5.4.0): default 2D center [10, 5] is accepted by
   add_force, but the first step() raises ValueError in a 3D engine.
"""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import CentralGravityForce

BOUNDS_3D = (10.0, 10.0, 10.0)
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


def _make_ball(entity_id: str, position, velocity=(0.0, 0.0, 0.0), mass=1.0) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=0.5,
        mass=mass,
        restitution=1.0,
        entity_id=entity_id,
    )


def test_central_gravity_pulls_ball_toward_center() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        CentralGravityForce(center=CENTER, center_mass=2.0, gravitational_constant=1.0)
    )
    engine.add_entity(_make_ball("captive", position=(6.0, 6.0, 6.0)))

    engine.step(DT)

    state = _state_of(engine, "captive")

    # F = (c - p) * (G*M*m / r^2) with r^2 = 3, G=1, M=2, m=1
    #   = (-1, -1, -1) * (2/3) = (-2/3, -2/3, -2/3)  -> magnitude (2/3)*sqrt(3)
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    gravity = state["applied_forces"][0]
    assert gravity["name"] == "CentralGravity"
    np.testing.assert_allclose(
        gravity["vector"], (-2.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        gravity["magnitude"], (2.0 / 3.0) * np.sqrt(3.0), rtol=RTOL, atol=ATOL
    )

    # a = F/m = (-2/3, ...); semi-implicit Euler: v1 = a*dt, p1 = p0 + v1*dt.
    np.testing.assert_allclose(
        state["acceleration"], (-2.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0), rtol=RTOL, atol=ATOL
    )
    v1 = -2.0 / 3.0 * DT
    np.testing.assert_allclose(state["velocity"], (v1, v1, v1), rtol=RTOL, atol=ATOL)
    p1 = 6.0 + v1 * DT
    np.testing.assert_allclose(state["position"], (p1, p1, p1), rtol=RTOL, atol=ATOL)


def test_central_gravity_magnitude_falls_off_with_inverse_square() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        CentralGravityForce(center=CENTER, center_mass=2.0, gravitational_constant=1.0)
    )
    # Same mass, distances r=1 and r=2 from the center (separated enough that
    # the balls never touch each other: radius 0.3 -> collision distance 0.6).
    engine.add_entity(_make_ball("near", position=(6.0, 5.0, 5.0)))
    engine.add_entity(_make_ball("far", position=(7.0, 5.0, 5.0)))

    engine.step(DT)

    near = _state_of(engine, "near")
    far = _state_of(engine, "far")

    # G=1, M=2, m=1: F(r=1) = (-1,0,0)*(2/1) = (-2,0,0); F(r=2) = (-2,0,0)*(2/4) = (-1,0,0).
    # Both point straight at the center (-x); magnitudes 2 and 1 -> ratio 2 = (2r/r)^2.
    assert len(near["applied_forces"]) == 1
    assert len(far["applied_forces"]) == 1
    np.testing.assert_allclose(
        near["applied_forces"][0]["vector"], (-2.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        far["applied_forces"][0]["vector"], (-1.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        near["applied_forces"][0]["magnitude"] / far["applied_forces"][0]["magnitude"],
        2.0,
        rtol=RTOL,
        atol=ATOL,
    )


def test_central_gravity_potential_energy_contribution() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        CentralGravityForce(center=CENTER, center_mass=2.0, gravitational_constant=1.0)
    )
    # Ball m=3 at distance r=3 from the center, moving at |v| = 1 in x.
    engine.add_entity(_make_ball("energetic", position=(5.0, 5.0, 8.0), velocity=(1.0, 0.0, 0.0), mass=3.0))

    # Energies are readable before any step (live state).
    energies = engine.get_energies()
    np.testing.assert_allclose(energies["kinetic"], 0.5 * 3.0 * 1.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["potential"], -2.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["total"], -0.5, rtol=RTOL, atol=ATOL)


def test_2d_center_fails_fast_in_3d_engine() -> None:
    """Default 2D center [10, 5] must not run silently in a 3D engine (§5.4.0)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    two_d_center = CentralGravityForce()  # default center = [10, 5]

    # Registration itself must not raise; the rejection happens at apply time.
    engine.add_force(two_d_center)

    engine.add_entity(_make_ball("probe", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
