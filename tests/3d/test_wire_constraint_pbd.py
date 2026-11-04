"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals; state is read via public API only
  (`get_inventory_data`).
- Analytic expectations use the pipeline frozen in §5.1.3: semi-implicit Euler,
  then PBD constraint projection, then velocity recompute v = (p - p_prev)/dt.

Cases (WireConstraintPBDForce in 3D, §5.4.7):
1. Orbit on the wire — a ball with tangential initial velocity stays exactly on
   the fixed-radius sphere around the center after each of 10 steps, while the
   wire itself contributes exactly zero force (constraint-only).
2. Snap-to-wire (§5.4.7 concrete case) — a resting ball at (6,5,5) with wire
   center (5,5,5), radius 2: one step projects it radially to (7,5,5), and the
   velocity recompute (§5.1.3 step 6) yields v = (radius - r)/dt * u = (10, 0, 0).
"""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import WireConstraintPBDForce

BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

CENTER = np.array([5.0, 5.0, 5.0])
WIRE_RADIUS = 2.0


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(entity_id: str, position, velocity) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def test_ball_with_initial_velocity_stays_on_wire_for_every_step() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(WireConstraintPBDForce(center=CENTER, radius=WIRE_RADIUS))

    # Start ON the wire (r=2 from the center) with a tangential velocity,
    # so the ball orbits in the x-y plane around (5,5,5).
    engine.add_entity(
        _make_ball("orbiter", position=(7.0, 5.0, 5.0), velocity=(0.0, 3.0, 0.0))
    )

    for step in range(1, 11):
        engine.step(DT)
        state = _state_of(engine, "orbiter")

        # The wire is constraint-only: its applied force is exactly zero (§5.4.7).
        assert len(state["applied_forces"]) == 1, state["applied_forces"]
        wire = state["applied_forces"][0]
        assert wire["name"] == "WireConstraintPBD"
        np.testing.assert_array_equal(
            np.asarray(wire["vector"]), [0.0, 0.0, 0.0]
        )

        # Distance to the center stays exactly the wire radius after every step.
        p = np.asarray(state["position"], dtype=np.float64)
        distance = np.linalg.norm(p - CENTER)
        np.testing.assert_allclose(
            distance,
            WIRE_RADIUS,
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"step {step}: ball left the wire (distance={distance})",
        )

        # The ball keeps orbiting: nonzero speed, and the constraint never
        # injects energy (speed stays near the initial 3.0).
        speed = float(
            np.linalg.norm(np.asarray(state["velocity"], dtype=np.float64))
        )
        assert 1.5 < speed < 3.05, f"step {step}: implausible orbit speed {speed}"


def test_wire_snaps_resting_ball_onto_shell() -> None:
    """§5.4.7 concrete case + §5.1.3 step 6 velocity recompute.

    Resting ball at (6,5,5) — inside the wire (distance 1 < radius 2):
      - free integration leaves it at (6,5,5) (the wire applies no force),
      - the constraint projects it radially onto the shell: (7,5,5),
      - velocity is recomputed as (p_final - p_prev)/dt = (10, 0, 0).
    """
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(WireConstraintPBDForce(center=CENTER, radius=WIRE_RADIUS))
    engine.add_entity(
        _make_ball("snapper", position=(6.0, 5.0, 5.0), velocity=(0.0, 0.0, 0.0))
    )

    engine.step(DT)

    state = _state_of(engine, "snapper")

    # Spec concrete case: projected radially onto the r=2 shell.
    np.testing.assert_allclose(
        state["position"], (7.0, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )
    # Velocity recompute after the projection: (7-6)/dt along +x.
    np.testing.assert_allclose(
        state["velocity"], (10.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    # Constraint-only: the tracked force stays exactly zero.
    np.testing.assert_array_equal(
        np.asarray(state["applied_forces"][0]["vector"]), [0.0, 0.0, 0.0]
    )
