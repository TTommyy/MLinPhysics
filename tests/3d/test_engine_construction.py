"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins ENGINE CONSTRUCTION (§5.1.1), the step-pipeline no-op guards
(§5.1.3) and storage growth observed behaviorally (§9).

Split (probe-frozen against the current engine):
- GREEN today (back-compat / stability pins): bounds tuple round-trip in both
  dimensions — a 3-bounds engine constructs and echoes its bounds exactly
  (nothing dimensional happens before the first entity); supported entity
  types `[Ball, RectangleObstacle, CircleObstacle]`; fresh-engine defaults
  (`is_paused()` False, `friction_enabled` True) and the empty surface
  (inventory [], render [], counts {}) for BOTH dimensions; remove-unknown-id
  silent no-op; `clear()`; `bvh=False`; paused step as a bit-exact no-op; and
  a 20-ball drift grid in 2D (storage growth beyond the initial capacity).
- RED today (new API §5.1.1/§6 and new guard §5.1.3):
  * `engine.dimensions` does not exist yet in EITHER dimension — must become
    a read-only property (2D -> 2, 3D -> 3; assignment raises AttributeError);
  * bounds are not validated AT ALL today — length not in {2, 3} and zero /
    negative / non-finite components must raise ValueError at __init__ (§6);
  * dt <= 0 / non-finite dt is NOT a no-op today: the PBD velocity recompute
    divides by dt, so 2D step(0.0) NaNs the velocities and step(-1.0)/inf/nan
    NaN the positions (probe-frozen). §5.1.3 adds the precondition guard:
    any dt <= 0 or non-finite dt must leave the state bit-exact unchanged.
    This pin is red today in both dimensions BY DESIGN.
  * the 3D twin of the 20-ball drift grid dies at the first add_entity
    ((3,) -> (2,) storage broadcast) until 3D storage lands.

State is read ONLY through the public APIs (`get_inventory_data`,
`get_entity_counts_by_type`, `get_render_data`) — no engine internals.
"""

import numpy as np
import pytest

from physics_sim import (
    Ball,
    CircleObstacle,
    NumpyPhysicsEngine,
    RectangleObstacle,
)

DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

BOUNDS_2D = (10.0, 10.0)
BOUNDS_3D = (10.0, 10.0, 10.0)

# 4 x 5 = 20 balls, spacing >= 2.0 > r1+r2 = 1.0 -> no contacts, no boundary hits.
GRID_X = (1.25, 3.75, 6.25, 8.75)
GRID_Y = (1.0, 3.0, 5.0, 7.0, 9.0)


def _ball(entity_id, position, velocity):
    return Ball(
        position=np.array(position, dtype=np.float64),
        velocity=np.array(velocity, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def _state_of(engine, entity_id):
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory")


# ---------------------------------------------------------------------------
# GREEN today — 2D back-compat pins and the already-working construction
# surface (must STAY green after the 3D implementation lands).
# ---------------------------------------------------------------------------


def test_bounds_round_trip_2d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    assert engine.bounds == (10.0, 10.0)
    assert isinstance(engine.bounds, tuple) and len(engine.bounds) == 2


def test_bounds_round_trip_3d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    assert engine.bounds == (10.0, 10.0, 10.0)
    assert isinstance(engine.bounds, tuple) and len(engine.bounds) == 3

    floats = NumpyPhysicsEngine(bounds=(10.5, 9.5, 8.5))
    assert floats.bounds == (10.5, 9.5, 8.5)


def test_supported_entity_types_unchanged():
    for bounds in (BOUNDS_2D, BOUNDS_3D):
        engine = NumpyPhysicsEngine(bounds=bounds)
        assert engine.get_supported_entity_types() == [
            Ball,
            RectangleObstacle,
            CircleObstacle,
        ]


def test_fresh_engine_defaults_and_empty_surface():
    for bounds in (BOUNDS_2D, BOUNDS_3D):
        engine = NumpyPhysicsEngine(bounds=bounds)
        assert engine.is_paused() is False
        assert engine.friction_enabled is True
        assert engine.get_inventory_data() == []
        assert engine.get_render_data() == []
        assert engine.get_entity_counts_by_type() == {}
        engine.step(DT)  # empty engine: clean no-op
        assert engine.get_inventory_data() == []
        assert engine.get_entity_counts_by_type() == {}


def test_remove_unknown_id_is_silent_noop():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.remove_entity("ghost")
    assert engine.get_inventory_data() == []


def test_clear_empties_engine():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (2.0, 0.0)))
    engine.step(DT)
    assert len(engine.get_inventory_data()) == 1

    engine.clear()
    assert engine.get_inventory_data() == []
    assert engine.get_entity_counts_by_type() == {}


def test_bvh_false_constructs_and_steps():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D, bvh=False)
    engine.add_entity(_ball("b1", (5.0, 5.0), (1.0, 0.0)))
    engine.step(DT)
    state = _state_of(engine, "b1")
    assert np.allclose(state["position"], (5.1, 5.0), rtol=RTOL, atol=ATOL)


def test_paused_step_is_bitexact_noop():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (2.0, 0.0)))
    engine.pause()
    assert engine.is_paused() is True

    engine.step(DT)
    state = _state_of(engine, "b1")
    assert tuple(state["position"]) == (5.0, 5.0)
    assert tuple(state["velocity"]) == (2.0, 0.0)
    assert state["applied_forces"] == []

    engine.toggle_pause()
    assert engine.is_paused() is False
    engine.step(DT)
    state = _state_of(engine, "b1")
    assert tuple(state["position"]) == (5.2, 5.0)


def test_storage_growth_20_balls_2d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    i = 0
    for x in GRID_X:
        for y in GRID_Y:
            engine.add_entity(_ball(f"b{i}", (x, y), (0.5, 0.0)))
            i += 1

    assert len(engine.get_inventory_data()) == 20
    assert engine.get_entity_counts_by_type() == {"BALL": 20}

    engine.step(DT)
    engine.step(DT)
    states = {entry["id"]: entry for entry in engine.get_inventory_data()}
    assert len(states) == 20
    k = 0
    for x in GRID_X:
        for y in GRID_Y:
            state = states[f"b{k}"]
            k += 1
            assert np.allclose(state["position"], (x + 0.1, y), rtol=RTOL, atol=ATOL)
            assert np.allclose(state["velocity"], (0.5, 0.0), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# RED today — new API (§5.1.1, §6) and new pipeline guards (§5.1.3).
# ---------------------------------------------------------------------------


def test_dimensions_reports_engine_dimension():
    # `dimensions` is a NEW attribute (§5.1.1) — missing today in BOTH
    # dimensions, so this pin is red until the implementation lands.
    assert NumpyPhysicsEngine(bounds=BOUNDS_2D).dimensions == 2
    assert NumpyPhysicsEngine(bounds=BOUNDS_3D).dimensions == 3


def test_dimensions_is_read_only():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    with pytest.raises(AttributeError):
        engine.dimensions = 2


def test_invalid_bounds_length_raises_valueerror():
    # §6: len(bounds) must be 2 or 3 — today every variant constructs silently.
    for bounds in [(5.0,), (10.0, 10.0, 10.0, 10.0)]:
        with pytest.raises(ValueError):
            NumpyPhysicsEngine(bounds=bounds)


def test_invalid_bounds_components_raise_valueerror():
    # §6: every component must be finite and > 0 — none of this is checked today.
    for bounds in [
        (0.0, 10.0),
        (10.0, 10.0, 0.0),
        (10.0, -1.0, -1.0),
        (10.0, 10.0, np.inf),
        (10.0, 10.0, np.nan),
    ]:
        with pytest.raises(ValueError):
            NumpyPhysicsEngine(bounds=bounds)


def test_nonpositive_or_nonfinite_dt_is_bitexact_noop():
    # §5.1.3 NEW precondition guard: dt <= 0 or non-finite -> return, state
    # unchanged. Probe-frozen today: step(0.0) NaNs the velocities (PBD
    # velocity recompute divides by dt) and step(-1.0)/inf/nan NaN the
    # positions — red in BOTH dimensions by design.
    for dt in (0.0, -1.0, np.inf, np.nan):
        engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
        engine.add_entity(_ball("b1", (5.0, 5.0), (2.0, 0.0)))
        engine.step(dt)  # must not raise
        state = _state_of(engine, "b1")
        assert tuple(state["position"]) == (5.0, 5.0)
        assert tuple(state["velocity"]) == (2.0, 0.0)


def test_storage_growth_20_balls_3d():
    # 3D twin of the 2D drift grid: today the FIRST add_entity dies on the
    # (3,) -> (2,) storage broadcast; post-implementation all 20 balls drift.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    i = 0
    for x in GRID_X:
        for y in GRID_Y:
            engine.add_entity(_ball(f"b{i}", (x, y, 5.0), (0.5, 0.0, 0.0)))
            i += 1

    assert len(engine.get_inventory_data()) == 20
    assert engine.get_entity_counts_by_type() == {"BALL": 20}

    engine.step(DT)
    engine.step(DT)
    states = {entry["id"]: entry for entry in engine.get_inventory_data()}
    assert len(states) == 20
    k = 0
    for x in GRID_X:
        for y in GRID_Y:
            state = states[f"b{k}"]
            k += 1
            assert np.allclose(
                state["position"], (x + 0.1, y, 5.0), rtol=RTOL, atol=ATOL
            )
            assert np.allclose(
                state["velocity"], (0.5, 0.0, 0.0), rtol=RTOL, atol=ATOL
            )
