"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins the BALL-BALL collision layer (§5.6.2) plus the broadphase
behavioral contract (§5.6.1) in BOTH dimensions:
- 2D twins pass against the current engine TODAY (back-compat pins);
- 3D twins are red until the 3D implementation lands (§8).

Cases:
1. test_single_pair_elastic_concrete_2d/_3d — §5.6.2 concrete case, centered:
   two r=1 balls at (5,5[,5])/(6.5,5[,5]) with v=(±1,0[,0]). One dt=0.1 step
   integrates to overlap (separation 1.3 < 2.0), the resolution splits the
   0.7 overlap half/half and swaps velocities:
   p=(4.75,5[,5])/(6.75,5[,5]) (separation exactly r1+r2), v=(∓1,0[,0]).
2. test_fifty_head_on_pairs_all_collide_2d/_3d — 50 pairs on a collision
   course (user scenario): ball "a{k}" at (1, 1+2k[,5]) moving (0.5,0[,0]),
   ball "b{k}" at (2, 1+2k[,5]) moving (-0.5,0[,0]); r=0.5, m=1, e=1.
   The pairs start exactly touching (separation r1+r2), so the first
   integration step overlaps every pair. After one step EVERY pair must show:
   velocities swapped to (∓0.5, 0[,0]), separation exactly 1.0, lane
   coordinate untouched. Checked for BOTH bvh=True and bvh=False engines,
   which must produce identical states (§5.6.1: bvh=True ≡ bvh=False).
3. test_bvh_steps_faster_than_bruteforce_2d/_3d — the 50-pair world stepped
   100 times inside narrow x bounds: the BVH engine must be faster than the
   brute-force engine (measured on this machine: ~30x; brute force pays the
   O(n^2) pair check every step even when no pair is colliding).
"""

import time

import numpy as np

from physics_sim import Ball, NumpyPhysicsEngine

N_PAIRS = 50
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12
TIMING_STEPS = 100
LANE_SPACING = 2.0


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _inventory(engine: NumpyPhysicsEngine) -> dict:
    """All entities by id from the public inventory API."""
    return {entry["id"]: entry for entry in engine.get_inventory_data()}


def _make_ball(entity_id: str, position, velocity, radius: float = 0.5) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=radius,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def _build_pair_world(dims: int, bvh_flag: bool) -> NumpyPhysicsEngine:
    """The 50-pair head-on collision-course scenario in `dims` dimensions.

    Pair k lives on lane y = 1 + 2k: "a{k}" starts at x=1 moving +x at 0.5,
    "b{k}" starts at x=2 moving -x at 0.5 — exactly touching head-on, so the
    first integration step overlaps every pair and all 50 must collide.
    Lanes are 2 units apart (> r1+r2), so pairs never interact cross-lane.
    """
    span = LANE_SPACING * N_PAIRS + 2.0
    if dims == 2:
        bounds = (10.0, span)

        def lane(x: float, k: int):
            return (x, 1.0 + LANE_SPACING * k)

        def heading(vx: float):
            return (vx, 0.0)

    else:
        bounds = (10.0, span, 10.0)

        def lane(x: float, k: int):
            return (x, 1.0 + LANE_SPACING * k, 5.0)

        def heading(vx: float):
            return (vx, 0.0, 0.0)

    engine = NumpyPhysicsEngine(bounds=bounds, bvh=bvh_flag)
    for k in range(N_PAIRS):
        engine.add_entity(_make_ball(f"a{k}", lane(1.0, k), heading(0.5)))
        engine.add_entity(_make_ball(f"b{k}", lane(2.0, k), heading(-0.5)))
    return engine


def _assert_pair_resolved(a: dict, b: dict, lane_y: float, dims: int) -> None:
    """One head-on pair after its collision: swapped velocities, exact contact."""
    if dims == 2:
        a_pos, b_pos = (1.0, lane_y), (2.0, lane_y)
    else:
        a_pos, b_pos = (1.0, lane_y, 5.0), (2.0, lane_y, 5.0)
    tail = (0.0,) * (dims - 1)  # zero components after vx: 2D -> (0.0,), 3D -> (0.0, 0.0)

    # Equal masses, e=1, head-on: velocity components along the normal swap.
    np.testing.assert_allclose(a["velocity"], (-0.5, *tail), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b["velocity"], (0.5, *tail), rtol=RTOL, atol=ATOL)

    # Full overlap correction: separation is exactly r1 + r2 = 1.0 (§5.6.2).
    pa = np.asarray(a["position"], dtype=np.float64)
    pb = np.asarray(b["position"], dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(pb - pa), 1.0, rtol=RTOL, atol=ATOL)

    # Positions restored to touching contact; lane coordinate untouched.
    np.testing.assert_allclose(pa, a_pos, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(pb, b_pos, rtol=RTOL, atol=ATOL)


def _assert_concrete_swap(engine: NumpyPhysicsEngine, dims: int) -> None:
    """§5.6.2 concrete case expectations after one step."""
    left = _state_of(engine, "l")
    right = _state_of(engine, "r")
    if dims == 2:
        v_left, v_right = (-1.0, 0.0), (1.0, 0.0)
        p_left, p_right = (4.75, 5.0), (6.75, 5.0)
    else:
        v_left, v_right = (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        p_left, p_right = (4.75, 5.0, 5.0), (6.75, 5.0, 5.0)

    np.testing.assert_allclose(left["velocity"], v_left, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(right["velocity"], v_right, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(left["position"], p_left, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(right["position"], p_right, rtol=RTOL, atol=ATOL)

    separation = np.linalg.norm(
        np.asarray(right["position"]) - np.asarray(left["position"])
    )
    np.testing.assert_allclose(separation, 2.0, rtol=RTOL, atol=ATOL)


def test_single_pair_elastic_concrete_2d() -> None:
    """§5.6.2 concrete ball-ball case (centered) — passes against 2D today."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0), bvh=True)
    engine.add_entity(_make_ball("l", (5.0, 5.0), (1.0, 0.0), radius=1.0))
    engine.add_entity(_make_ball("r", (6.5, 5.0), (-1.0, 0.0), radius=1.0))
    engine.step(DT)
    _assert_concrete_swap(engine, dims=2)


def test_single_pair_elastic_concrete_3d() -> None:
    """Same case in 3D (center plane z=5) — red until the 3D engine lands."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0), bvh=True)
    engine.add_entity(_make_ball("l", (5.0, 5.0, 5.0), (1.0, 0.0, 0.0), radius=1.0))
    engine.add_entity(_make_ball("r", (6.5, 5.0, 5.0), (-1.0, 0.0, 0.0), radius=1.0))
    engine.step(DT)
    _assert_concrete_swap(engine, dims=3)


def test_fifty_head_on_pairs_all_collide_2d() -> None:
    """All 50 collisions detected and resolved, identically via BVH and brute force."""
    bvh_engine = _build_pair_world(dims=2, bvh_flag=True)
    brute_engine = _build_pair_world(dims=2, bvh_flag=False)

    bvh_engine.step(DT)
    brute_engine.step(DT)

    inv_bvh = _inventory(bvh_engine)
    inv_brute = _inventory(brute_engine)
    assert len(inv_bvh) == 2 * N_PAIRS, "every ball must still be alive"

    for k in range(N_PAIRS):
        lane_y = 1.0 + LANE_SPACING * k
        # (a) every pair collided and resolved — on the BVH engine...
        _assert_pair_resolved(inv_bvh[f"a{k}"], inv_bvh[f"b{k}"], lane_y, dims=2)
        # ...and on the brute-force engine.
        _assert_pair_resolved(inv_brute[f"a{k}"], inv_brute[f"b{k}"], lane_y, dims=2)
        # (b) both algorithms land in the same state (bvh=True ≡ bvh=False).
        for pid in (f"a{k}", f"b{k}"):
            np.testing.assert_allclose(
                inv_bvh[pid]["position"], inv_brute[pid]["position"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                inv_bvh[pid]["velocity"], inv_brute[pid]["velocity"], rtol=0, atol=1e-12
            )


def test_fifty_head_on_pairs_all_collide_3d() -> None:
    """3D twin of the 50-pair scenario (lane plane z=5) — red until 3D lands."""
    bvh_engine = _build_pair_world(dims=3, bvh_flag=True)
    brute_engine = _build_pair_world(dims=3, bvh_flag=False)

    bvh_engine.step(DT)
    brute_engine.step(DT)

    inv_bvh = _inventory(bvh_engine)
    inv_brute = _inventory(brute_engine)
    assert len(inv_bvh) == 2 * N_PAIRS, "every ball must still be alive"

    for k in range(N_PAIRS):
        lane_y = 1.0 + LANE_SPACING * k
        _assert_pair_resolved(inv_bvh[f"a{k}"], inv_bvh[f"b{k}"], lane_y, dims=3)
        _assert_pair_resolved(inv_brute[f"a{k}"], inv_brute[f"b{k}"], lane_y, dims=3)
        for pid in (f"a{k}", f"b{k}"):
            np.testing.assert_allclose(
                inv_bvh[pid]["position"], inv_brute[pid]["position"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                inv_bvh[pid]["velocity"], inv_brute[pid]["velocity"], rtol=0, atol=1e-12
            )


def test_bvh_steps_faster_than_bruteforce_2d() -> None:
    """The BVH engine must out-step the brute-force engine on the 50-pair world."""

    def timed(bvh_flag: bool) -> float:
        engine = _build_pair_world(dims=2, bvh_flag=bvh_flag)
        engine.step(DT)  # warm-up (first-touch numba compile)
        start = time.perf_counter()
        for _ in range(TIMING_STEPS):
            engine.step(DT)
        return time.perf_counter() - start

    t_bvh = timed(True)
    t_brute = timed(False)

    assert t_bvh < t_brute, (
        f"BVH broadphase should outperform brute force: "
        f"bvh={t_bvh * 1e3:.1f}ms vs brute={t_brute * 1e3:.1f}ms"
    )


def test_bvh_steps_faster_than_bruteforce_3d() -> None:
    """3D twin of the timing test — red until the 3D engine lands."""

    def timed(bvh_flag: bool) -> float:
        engine = _build_pair_world(dims=3, bvh_flag=bvh_flag)
        engine.step(DT)  # warm-up (first-touch numba compile)
        start = time.perf_counter()
        for _ in range(TIMING_STEPS):
            engine.step(DT)
        return time.perf_counter() - start

    t_bvh = timed(True)
    t_brute = timed(False)

    assert t_bvh < t_brute, (
        f"3D BVH broadphase should outperform brute force: "
        f"bvh={t_bvh * 1e3:.1f}ms vs brute={t_brute * 1e3:.1f}ms"
    )
