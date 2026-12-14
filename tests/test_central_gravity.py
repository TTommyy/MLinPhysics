"""
Style rules for this directory:
- No access to engine internals; state is read via public API only
  (`get_inventory_data`, `get_energies`).
- Analytic expectations use the semi-implicit Euler pipeline

Cases (CentralGravityForce in 3D, §5.4.3):
1. Attraction toward the center — diagonal offset:
   c=(5,5,5), G=1, M=2, m=1, p0=(6,6,6), v0=0, dt=0.1, r^2=3
   -> |F| = G*M*m / r^2 = 2/3, along (c-p)/r, so each component is -2/(3*sqrt(3))
   -> v1 = F/m * dt, p1 = p0 + v1*dt
2. Inverse-square falloff — balls at r and 2r feel |F| in ratio 4:1
   (r=1 -> |F|=2, r=2 -> |F|=0.5).
3. Potential energy (§5.4.3 + §5.7): PE = -G*M*m/r; ball m=3 at r=3 -> PE=-2,
   plus KE = 0.5*m*|v|^2 from the same engine snapshot.
4. The force is the slope of the potential energy, in 2D and 3D.
5. Total energy stays the same over an eccentric orbit.
6. Fail-fast dimension rule (§5.4.0): default 2D center [10, 5] is accepted by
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

    # |F| = G*M*m / r^2 = 2/3 with r^2 = 3, G=1, M=2, m=1, along (-1, -1, -1) / sqrt(3)
    component = -2.0 / (3.0 * np.sqrt(3.0))
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    gravity = state["applied_forces"][0]
    assert gravity["name"] == "CentralGravity"
    np.testing.assert_allclose(
        gravity["vector"], (component,) * 3, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(gravity["magnitude"], 2.0 / 3.0, rtol=RTOL, atol=ATOL)

    # a = F/m; semi-implicit Euler: v1 = a*dt, p1 = p0 + v1*dt.
    np.testing.assert_allclose(
        state["acceleration"], (component,) * 3, rtol=RTOL, atol=ATOL
    )
    v1 = component * DT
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

    # G=1, M=2, m=1: |F(r=1)| = 2/1 = 2 and |F(r=2)| = 2/4 = 0.5 -> ratio 4 = (2r/r)^2.
    # Both point straight at the center (-x).
    assert len(near["applied_forces"]) == 1
    assert len(far["applied_forces"]) == 1
    np.testing.assert_allclose(
        near["applied_forces"][0]["vector"], (-2.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        far["applied_forces"][0]["vector"], (-0.5, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        near["applied_forces"][0]["magnitude"] / far["applied_forces"][0]["magnitude"],
        4.0,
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


@pytest.mark.parametrize("dims", [2, 3])
def test_central_gravity_force_is_the_slope_of_its_potential(dims: int) -> None:
    force = CentralGravityForce(center=CENTER[:dims], center_mass=2.0)
    position = np.array([6.5, 3.0, 5.7])[:dims]
    masses = np.array([3.0])
    h = 1e-5

    def potential(offset: np.ndarray) -> float:
        return force.get_potential_energy_contribution(
            positions=(position + offset)[None], masses=masses
        )

    slope = [(potential(h * axis) - potential(-h * axis)) / (2 * h) for axis in np.eye(dims)]
    vector = force.apply_force(
        positions=position[None],
        velocities=np.zeros((1, dims)),
        masses=masses,
        entity_types=np.zeros(1, dtype=np.int64),
        dt=DT,
    )[0]

    np.testing.assert_allclose(vector, -np.array(slope), rtol=1e-6)


def test_total_energy_stays_the_same_over_an_eccentric_orbit() -> None:
    engine = NumpyPhysicsEngine(bounds=(40.0, 40.0))
    engine.add_force(CentralGravityForce(center=(20.0, 20.0), center_mass=8.0))
    engine.add_entity(_make_ball("moon", position=(24.0, 20.0), velocity=(0.0, 1.1)))
    start = engine.get_energies()["total"]

    totals = []
    for _ in range(60 * 60):
        engine.step(1.0 / 60.0)
        totals.append(engine.get_energies()["total"])

    np.testing.assert_allclose(totals, start, rtol=0.05)


def test_2d_center_fails_fast_in_3d_engine() -> None:
    """Default 2D center [10, 5] must not run silently in a 3D engine (§5.4.0)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    two_d_center = CentralGravityForce()  # default center = [10, 5]

    # Registration itself must not raise; the rejection happens at apply time.
    engine.add_force(two_d_center)

    engine.add_entity(_make_ball("probe", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
