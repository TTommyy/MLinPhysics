"""
Style rules for this directory:
- No access to engine internals; state is read via public API only
  (`get_inventory_data`, `get_energies`).
- Analytic expectations use the semi-implicit Euler pipeline

Cases (CentralGravityForce in 3D, §5.4.3). The pull is softened over e = SOFTENING:
F = G*M*m * (c-p) / (r^2 + e^2)^(3/2) and PE = -G*M*m / sqrt(r^2 + e^2)
1. Attraction toward the center — diagonal offset:
   c=(5,5,5), G=1, M=2, m=1, p0=(6,6,6), v0=0, dt=0.1, r^2=3
   -> each component is -2 / (3 + e^2)^(3/2)
   -> v1 = F/m * dt, p1 = p0 + v1*dt
2. Inverse-square falloff — balls at r and 2r feel |F| in a ratio of nearly 4:1.
3. Potential energy (§5.4.3 + §5.7): ball m=3 at r=3 -> PE = -6 / sqrt(9 + e^2),
   plus KE = 0.5*m*|v|^2 from the same engine snapshot.
4. The force is the slope of the potential energy, in 2D and 3D.
5. Total energy stays the same over an eccentric orbit.
6. A ball that falls straight through the center isn't flung out, and there is no pull
   at the center itself.
7. Fail-fast dimension rule (§5.4.0): default 2D center [10, 5] is accepted by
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
SOFTENING = 0.1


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

    # G*M*m = 2, r^2 = 3, c-p = (-1, -1, -1)
    component = -2.0 / (3.0 + SOFTENING**2) ** 1.5
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    gravity = state["applied_forces"][0]
    assert gravity["name"] == "CentralGravity"
    np.testing.assert_allclose(
        gravity["vector"], (component,) * 3, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        gravity["magnitude"], -component * np.sqrt(3.0), rtol=RTOL, atol=ATOL
    )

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

    # Both point straight at the center (-x). Softening takes 1.5% at r=1.
    near_pull = 2.0 / (1.0 + SOFTENING**2) ** 1.5
    far_pull = 2.0 * 2.0 / (4.0 + SOFTENING**2) ** 1.5
    assert len(near["applied_forces"]) == 1
    assert len(far["applied_forces"]) == 1
    np.testing.assert_allclose(
        near["applied_forces"][0]["vector"], (-near_pull, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        far["applied_forces"][0]["vector"], (-far_pull, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        near["applied_forces"][0]["magnitude"] / far["applied_forces"][0]["magnitude"],
        4.0,
        rtol=0.02,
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
    potential = -6.0 / np.sqrt(9.0 + SOFTENING**2)
    np.testing.assert_allclose(energies["potential"], potential, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["total"], 1.5 + potential, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("offset", [(1.5, -2.0, 0.7), (0.06, 0.03, -0.02)])
@pytest.mark.parametrize("dims", [2, 3])
def test_central_gravity_force_is_the_slope_of_its_potential(dims: int, offset) -> None:
    force = CentralGravityForce(center=CENTER[:dims], center_mass=2.0)
    position = (CENTER + offset)[:dims]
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


@pytest.mark.parametrize("center_mass, limit", [(2.0, 1.5), (50.0, 10.0)])
def test_falling_through_the_center_does_not_fling_a_ball_out(
    center_mass: float, limit: float
) -> None:
    engine = NumpyPhysicsEngine(bounds=(20.0, 20.0))
    engine.add_force(CentralGravityForce(center=(10.0, 10.0), center_mass=center_mass))
    engine.add_entity(_make_ball("diver", position=(13.0, 10.0), velocity=(0.0, 0.0)))

    speeds = []
    for _ in range(60 * 60):
        engine.step(1.0 / 60.0)
        speeds.append(_state_of(engine, "diver")["speed"])

    # With infinitely small steps, a ball from far away would have this speed at the center.
    # Steps of 1/60 s are long compared to a pass, so it gains some, more with a heavy center.
    exact = np.sqrt(2.0 * center_mass / SOFTENING)
    assert max(speeds) < limit * exact


def test_there_is_no_pull_at_the_center() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(CentralGravityForce(center=CENTER))
    engine.add_entity(_make_ball("resting", position=CENTER))
    engine.step(DT)
    assert _state_of(engine, "resting")["speed"] == 0.0


def test_2d_center_fails_fast_in_3d_engine() -> None:
    """Default 2D center [10, 5] must not run silently in a 3D engine (§5.4.0)."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    two_d_center = CentralGravityForce()  # default center = [10, 5]

    # Registration itself must not raise; the rejection happens at apply time.
    engine.add_force(two_d_center)

    engine.add_entity(_make_ball("probe", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
