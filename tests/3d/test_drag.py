"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals; state is read via public API only
  (`get_inventory_data`, `get_energies`).
- Analytic expectations use the semi-implicit Euler pipeline frozen in §5.1.3.

Cases (DragForce in 3D, §5.4.2):
1. Linear drag — spec concrete case: v=(3,0,4) (speed 5), C_D=0.47 (Ball default),
   A=pi*0.25 (r=0.5) -> k = C_D*A; F = -k*v = (-1.1074..., 0, -1.4766...);
   drag contributes zero potential energy (§5.4.9).
2. Quadratic drag — F = -(1/2)*rho*C_D*A*|v|^2 * v_hat with rho=1.225 (default):
   antiparallel to v, magnitude (1/2)*rho*C_D*A*s^2.
3. Direction preservation — drag only ever scales velocity down: a ball moving
   along the (1,1,1) diagonal keeps exactly that direction while its speed
   strictly decreases over many steps.
4. Speed threshold — a ball at rest, and one slower than 0.001, feel exactly
   zero drag; a normal-speed ball in the same engine does not.
"""

import numpy as np
import pytest

from physics_sim import Ball, DragForce, NumpyPhysicsEngine

BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

DRAG_COEFF = 0.47  # Ball default
AREA = np.pi * 0.5**2  # cross-section of a radius-0.5 ball: A = pi*r^2
K = DRAG_COEFF * AREA  # linear-drag factor


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(
    entity_id: str,
    position,
    velocity,
    mass: float = 1.0,
    drag_coefficient: float = DRAG_COEFF,
) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=0.5,
        mass=mass,
        restitution=1.0,
        drag_coefficient=drag_coefficient,
        entity_id=entity_id,
    )


def test_linear_drag_force_value_and_deceleration() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(DragForce(linear=True))
    engine.add_entity(_make_ball("skimming", position=(5.0, 5.0, 5.0), velocity=(3.0, 0.0, 4.0)))

    # Live energies before any step: KE = 0.5*1*5^2 = 12.5; drag adds no PE (§5.4.9).
    energies = engine.get_energies()
    np.testing.assert_allclose(energies["kinetic"], 12.5, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["potential"], 0.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(energies["total"], 12.5, rtol=RTOL, atol=ATOL)

    engine.step(DT)

    state = _state_of(engine, "skimming")

    # Linear model: F = -(C_D * A) * v, exactly antiparallel to v (§5.4.2).
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    drag = state["applied_forces"][0]
    assert drag["name"] == "Drag"
    np.testing.assert_allclose(
        drag["vector"], (-K * 3.0, 0.0, -K * 4.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(drag["magnitude"], K * 5.0, rtol=RTOL, atol=ATOL)

    # m=1 -> a = F; semi-implicit Euler: v1 = v0*(1 - K*dt), p1 = p0 + v1*dt.
    v1 = (1.0 - K * DT) * np.array([3.0, 0.0, 4.0])
    np.testing.assert_allclose(state["velocity"], v1, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        state["position"], np.array([5.0, 5.0, 5.0]) + v1 * DT, rtol=RTOL, atol=ATOL
    )


def test_quadratic_drag_force_value() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(DragForce(linear=False))  # fluid_density=1.225 default
    engine.add_entity(_make_ball("fast", position=(5.0, 5.0, 5.0), velocity=(3.0, 0.0, 4.0)))

    engine.step(DT)

    state = _state_of(engine, "fast")

    # Quadratic model: F = -(1/2)*rho*C_D*A*|v|^2 * v_hat = -c*v with c=(1/2)*rho*K*s.
    rho = 1.225
    speed = 5.0
    c = 0.5 * rho * K * speed
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    drag = state["applied_forces"][0]
    assert drag["name"] == "Drag"
    np.testing.assert_allclose(
        drag["vector"], (-c * 3.0, 0.0, -c * 4.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        drag["magnitude"], 0.5 * rho * K * speed * speed, rtol=RTOL, atol=ATOL
    )

    # Drag stays antiparallel to velocity: v1 = v0*(1 - c*dt) (m=1).
    v1 = (1.0 - c * DT) * np.array([3.0, 0.0, 4.0])
    np.testing.assert_allclose(state["velocity"], v1, rtol=RTOL, atol=ATOL)
    assert np.linalg.norm(v1) < speed, "quadratic drag must slow the ball down"


def test_drag_preserves_direction_and_slows_ball_over_many_steps() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(DragForce(linear=True))
    engine.add_entity(_make_ball("diagonal", position=(5.0, 5.0, 5.0), velocity=(1.0, 1.0, 1.0)))

    diagonal = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    speeds = []
    for _ in range(10):
        engine.step(DT)
        state = _state_of(engine, "diagonal")
        v = np.asarray(state["velocity"], dtype=np.float64)
        # Drag never steers: the unit direction stays locked to the diagonal.
        np.testing.assert_allclose(v / np.linalg.norm(v), diagonal, rtol=RTOL, atol=ATOL)
        speeds.append(float(np.linalg.norm(v)))

    assert all(b < a for a, b in zip(speeds, speeds[1:])), (
        f"speed must strictly decrease every step, got {speeds}"
    )

    # Moving only along the diagonal, the ball stays on it: x == y == z.
    final = np.asarray(_state_of(engine, "diagonal")["position"], dtype=np.float64)
    np.testing.assert_allclose(final[0], final[1], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(final[1], final[2], rtol=RTOL, atol=ATOL)


def test_drag_zero_below_speed_threshold() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(DragForce(linear=True))
    # Three well-separated balls: at rest, crawling (speed 0.0005 < 0.001), moving.
    engine.add_entity(_make_ball("still", position=(2.0, 2.0, 2.0), velocity=(0.0, 0.0, 0.0)))
    engine.add_entity(
        _make_ball("crawling", position=(5.0, 2.0, 2.0), velocity=(0.0005, 0.0, 0.0))
    )
    engine.add_entity(_make_ball("moving", position=(8.0, 2.0, 2.0), velocity=(3.0, 0.0, 4.0)))

    engine.step(DT)

    still = _state_of(engine, "still")
    crawling = _state_of(engine, "crawling")
    moving = _state_of(engine, "moving")

    # At rest and below the 0.001 threshold: exactly zero drag force (§5.4.2).
    np.testing.assert_array_equal(
        np.asarray(still["applied_forces"][0]["vector"]), [0.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        np.asarray(crawling["applied_forces"][0]["vector"]), [0.0, 0.0, 0.0]
    )
    # A normal-speed ball in the same engine does feel drag.
    assert moving["applied_forces"][0]["magnitude"] > 0.0

    # The resting ball neither moves nor gains velocity.
    assert tuple(still["position"]) == (2.0, 2.0, 2.0)
    assert tuple(still["velocity"]) == (0.0, 0.0, 0.0)
