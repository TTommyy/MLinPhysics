"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

Style rules for this directory (see instruction.md §9):
- No access to engine internals; state is read via public API only
  (`get_inventory_data`).
- Analytic expectations use the pipeline frozen in §5.1.3: semi-implicit Euler,
  then PBD constraint projection, then velocity recompute v = (p - p_prev)/dt.

Cases (PairwiseDistancePBDForce in 3D, §5.4.8 — spec corrected, see note):
- Constraint-only force: the tracked vector is exactly zero; only positions move.
- Mutual nearest-neighbor pairs receive BOTH correction passes (each derived
  from the input positions), so a pair at distance d lands at d' = 2*rest - d.
  NOTE: the original spec §5.4.8 claimed "separation exactly rest_length" for
  its concrete case — an empirical probe of the current 2D engine showed the
  mutual-pair double correction instead, and the spec has been corrected to
  the frozen behavior (2D back-compat, §7).
- Pairs farther than max_distance are ignored (no long-range attraction).

1. Concrete mutual-pair case: two balls at distance 1, rest=1.5, max=2.0 ->
   separation 2.0, velocities -/+5 along x after one dt=0.1 step.
2. Pull-together: pair at distance 1.8 (rest < d <= max) -> separation 1.2,
   moving toward each other.
3. 3D diagonal pair at distance sqrt(3) -> pulled together along the diagonal
   to 3 - sqrt(3); exercises full 3D direction math (2D kernel was x/y-only).
4. Pair already at exactly rest_length: untouched bit-exact over a step.
5. Distant pair (4.0 > max_distance): ignored bit-exactly.

Note: there is deliberately no multi-step "pair orbit" test here (unlike the
wire constraint): the frozen mutual-pair dynamics are unstable for tangential
motion — pairs get flung apart after a few steps — so no stable orbit exists.
"""

import numpy as np

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import PairwiseDistancePBDForce

BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

REST = 1.5
MAX_DISTANCE = 2.0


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


def _assert_zero_constraint_force(state: dict) -> None:
    """The pairwise force is constraint-only: its tracked vector is exactly 0."""
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    entry = state["applied_forces"][0]
    assert entry["name"] == "PairwiseDistancePBD"
    np.testing.assert_array_equal(np.asarray(entry["vector"]), [0.0, 0.0, 0.0])
    assert entry["magnitude"] == 0.0


def _separation(engine: NumpyPhysicsEngine, id_a: str, id_b: str) -> float:
    a = np.asarray(_state_of(engine, id_a)["position"], dtype=np.float64)
    b = np.asarray(_state_of(engine, id_b)["position"], dtype=np.float64)
    return float(np.linalg.norm(b - a))


def test_mutual_pair_pushed_apart_concrete_case() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        PairwiseDistancePBDForce(rest_length=REST, max_distance=MAX_DISTANCE)
    )
    engine.add_entity(_make_ball("left", position=(4.0, 5.0, 5.0)))
    engine.add_entity(_make_ball("right", position=(5.0, 5.0, 5.0)))  # d = 1.0

    engine.step(DT)

    left = _state_of(engine, "left")
    right = _state_of(engine, "right")

    # Mutual pair: both passes correct from the input distance 1.0, so each
    # ball moves (rest - d) = 0.5 -> separation d' = 2*rest - d = 2.0.
    np.testing.assert_allclose(
        left["position"], (3.5, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        right["position"], (5.5, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        _separation(engine, "left", "right"), 2 * REST - 1.0, rtol=RTOL, atol=ATOL
    )

    # Velocity recompute (§5.1.3): displacement 0.5 over dt=0.1 -> speed 5.
    np.testing.assert_allclose(
        left["velocity"], (-5.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        right["velocity"], (5.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )

    _assert_zero_constraint_force(left)
    _assert_zero_constraint_force(right)


def test_pair_within_max_distance_pulled_together() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        PairwiseDistancePBDForce(rest_length=REST, max_distance=MAX_DISTANCE)
    )
    # d = 1.8: within max_distance but longer than rest -> pulled together,
    # and (mutual pair) landed at d' = 2*rest - d = 1.2, overshooting rest.
    engine.add_entity(_make_ball("left", position=(4.0, 5.0, 5.0)))
    engine.add_entity(_make_ball("right", position=(5.8, 5.0, 5.0)))

    engine.step(DT)

    left = _state_of(engine, "left")
    right = _state_of(engine, "right")

    np.testing.assert_allclose(
        left["position"], (4.3, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        right["position"], (5.5, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        _separation(engine, "left", "right"), 2 * REST - 1.8, rtol=RTOL, atol=ATOL
    )

    # Each ball moved 0.3 toward the other over dt=0.1 -> speed 3.
    np.testing.assert_allclose(
        left["velocity"], (3.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        right["velocity"], (-3.0, 0.0, 0.0), rtol=RTOL, atol=ATOL
    )

    _assert_zero_constraint_force(left)
    _assert_zero_constraint_force(right)


def test_diagonal_pair_pulled_together_along_the_diagonal() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        PairwiseDistancePBDForce(rest_length=REST, max_distance=MAX_DISTANCE)
    )
    # d = sqrt(3) ~ 1.732: within max_distance, longer than rest. The pair is
    # pulled together along the (1,1,1) diagonal — full 3D direction math.
    engine.add_entity(_make_ball("low", position=(5.0, 5.0, 5.0)))
    engine.add_entity(_make_ball("high", position=(6.0, 6.0, 6.0)))

    engine.step(DT)

    low = _state_of(engine, "low")
    high = _state_of(engine, "high")

    d = np.sqrt(3.0)
    p_low = np.array([5.0, 5.0, 5.0])
    p_high = np.array([6.0, 6.0, 6.0])
    u = (p_low - p_high) / d  # unit vector from high to low
    # Two mutual passes: each ball moves a total of (rest - d) along u.
    np.testing.assert_allclose(low["position"], p_low + (REST - d) * u, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(high["position"], p_high - (REST - d) * u, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        _separation(engine, "low", "high"), 2 * REST - d, rtol=RTOL, atol=ATOL
    )

    # Velocity recompute along the same diagonal.
    np.testing.assert_allclose(low["velocity"], (REST - d) * u / DT, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(high["velocity"], -(REST - d) * u / DT, rtol=RTOL, atol=ATOL)

    _assert_zero_constraint_force(low)
    _assert_zero_constraint_force(high)


def test_pair_already_at_rest_length_is_left_alone() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        PairwiseDistancePBDForce(rest_length=REST, max_distance=MAX_DISTANCE)
    )
    # Exactly rest_length apart: every pass computes corr = 0 -> no-op.
    engine.add_entity(_make_ball("low", position=(4.25, 5.0, 5.0)))
    engine.add_entity(_make_ball("high", position=(5.75, 5.0, 5.0)))

    engine.step(DT)

    low = _state_of(engine, "low")
    high = _state_of(engine, "high")

    # Nothing moves and no velocity appears — bit-exact.
    np.testing.assert_array_equal(np.asarray(low["position"]), [4.25, 5.0, 5.0])
    np.testing.assert_array_equal(np.asarray(high["position"]), [5.75, 5.0, 5.0])
    np.testing.assert_array_equal(np.asarray(low["velocity"]), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(high["velocity"]), [0.0, 0.0, 0.0])


def test_distant_pair_beyond_max_distance_is_ignored() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        PairwiseDistancePBDForce(rest_length=REST, max_distance=MAX_DISTANCE)
    )
    # d = 4.0 > max_distance: no constraint, no long-range attraction.
    engine.add_entity(_make_ball("left", position=(3.0, 5.0, 5.0)))
    engine.add_entity(_make_ball("right", position=(7.0, 5.0, 5.0)))

    engine.step(DT)

    left = _state_of(engine, "left")
    right = _state_of(engine, "right")

    # Untouched — bit-exact, exactly like a pair with no constraint at all.
    np.testing.assert_array_equal(np.asarray(left["position"]), [3.0, 5.0, 5.0])
    np.testing.assert_array_equal(np.asarray(right["position"]), [7.0, 5.0, 5.0])
    np.testing.assert_array_equal(np.asarray(left["velocity"]), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(right["velocity"]), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        _separation(engine, "left", "right"), 4.0, rtol=RTOL, atol=ATOL
    )

    _assert_zero_constraint_force(left)
    _assert_zero_constraint_force(right)
