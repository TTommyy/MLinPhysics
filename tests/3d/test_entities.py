"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins ENTITY INITIALISATION AND ERROR THROWING (§5.3): constructor
validation (§5.3.2/§5.3.3), the add_entity accept/reject matrix (§5.3.5),
the RectangleObstacle depth rules, duplicate-id rejection (§5.1.2 new rule)
and unsupported-type rejection.

Split (probe-frozen against the current engine):
- GREEN today: valid 2D entities accepted by a 2D engine (counts, dynamic-only
  inventory, render types); a 3D-positioned Ball added to a 2D engine already
  raises ValueError (today via the (3,)->(2,) storage broadcast — the pin
  survives because dimension validation must raise the same error after
  implementation; nothing may leak into counts).
- RED today (new validation — none of it exists yet, probe-frozen):
  * constructors accept ANY vector today: Ball pos/vel length mismatch or
    length not in {2,3}, obstacle position length not in {2,3} must raise
    ValueError at __init__ (§5.3.2/§5.3.3);
  * RectangleObstacle has no `depth` parameter yet (TypeError on the kwarg):
    per spec, 2D position + depth -> ValueError; 3D position without depth ->
    ValueError; 3D depth <= 0 / non-finite -> ValueError; explicit
    `depth=None` is VALID for a 2D rectangle (spec signature
    `depth: float | None = None`);
  * the §5.3.5 matrix 3D column: 3D entities into the 3D engine (dies at the
    first add_entity storage broadcast today; RectangleObstacle+depth dies
    at construction), 2D entities into the 3D engine (silently ACCEPTED today —
    storage is (N,2) and 2D vectors fit), 3D-positioned obstacles into the
    2D engine (silently ACCEPTED today — obstacle positions never hit the
    storage broadcast; a 2D-visible new validation);
  * duplicate-id add_entity silently appends a second row today — §7 new
    rule: ValueError, and the first entity must remain untouched;
  * unsupported types (arbitrary objects, None) raise AttributeError today —
    must be ValueError in BOTH dimensions (§5.3.5).

Editing round-trip (§5.3.4) — probe-frozen against the current engine:
- GREEN today: every field reads back exactly from the editing object (a real
  Ball/RectangleObstacle/CircleObstacle instance); writes round-trip for
  position, velocity, radius (cross-section recomputed — verified
  behaviorally via a linear-drag run: |F| = C_D·pi·r^2·|v| with the NEW
  radius), mass, restitution, friction_coefficient, color; obstacle
  width/radius edits reflect in render data; unknown id -> edit None /
  update False; a wrong-width position update already raises ValueError
  (storage broadcast) and must stay ValueError.
- RED today: `Ball.drag_coefficient` is a read-only property (no setter) but
  §5.3.4 requires it to round-trip (stored `_drag_coeffs`); 2D rectangle
  editing objects have no `depth` attribute at all (spec: `depth is None`);
  all 3D editing twins (a 3D ball cannot even be added yet).

State is read ONLY through the public APIs (`get_inventory_data`,
`get_entity_counts_by_type`, `get_render_data`) — no engine internals.
"""

import numpy as np
import pytest

from physics_sim import (
    Ball,
    CircleObstacle,
    DragForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
)

DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

BOUNDS_2D = (10.0, 10.0)
BOUNDS_3D = (10.0, 10.0, 10.0)


def _ball(entity_id, position, velocity):
    return Ball(
        position=np.array(position, dtype=np.float64),
        velocity=np.array(velocity, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


# ---------------------------------------------------------------------------
# GREEN today — the already-working 2D accept column of the §5.3.5 matrix.
# ---------------------------------------------------------------------------


def test_valid_2d_entities_accepted_by_2d_engine():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (1.0, 0.0)))
    engine.add_entity(
        RectangleObstacle(
            entity_id="r1", position=(5.0, 5.0), width=2.0, height=1.0
        )
    )
    engine.add_entity(
        CircleObstacle(entity_id="c1", position=(7.0, 7.0), radius=1.0)
    )

    assert engine.get_entity_counts_by_type() == {
        "BALL": 1,
        "RECTANGLE_OBSTACLE": 1,
        "CIRCLE_OBSTACLE": 1,
    }

    # Inventory is dynamic-only: just the ball, position round-trips.
    inventory = {entry["id"]: entry for entry in engine.get_inventory_data()}
    assert set(inventory) == {"b1"}
    assert np.allclose(inventory["b1"]["position"], (5.0, 5.0), rtol=RTOL, atol=ATOL)

    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["b1"]["render_type"] == "circle"
    assert render["r1"]["render_type"] == "rectangle"
    assert render["c1"]["render_type"] == "circle_static"


def test_3d_ball_rejected_by_2d_engine():
    # §5.3.5 matrix, engine-dim-2 reject column. Already ValueError today
    # (storage broadcast); must stay ValueError (dimension validation) with
    # nothing leaking into the engine.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    with pytest.raises(ValueError):
        engine.add_entity(_ball("b3", (5.0, 5.0, 5.0), (0.0, 0.0, 0.0)))
    assert engine.get_entity_counts_by_type() == {}
    assert engine.get_inventory_data() == []


# ---------------------------------------------------------------------------
# RED today — new constructor validation, depth rules, and the 3D column of
# the §5.3.5 matrix (probe-frozen failure modes in the module docstring).
# ---------------------------------------------------------------------------


def test_valid_3d_entities_accepted_by_3d_engine():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(_ball("b1", (5.0, 5.0, 5.0), (1.0, 0.0, 0.0)))
    engine.add_entity(
        RectangleObstacle(
            entity_id="r1",
            position=(5.0, 5.0, 5.0),
            width=2.0,
            height=1.0,
            depth=1.5,
        )
    )
    engine.add_entity(
        CircleObstacle(entity_id="c1", position=(7.0, 7.0, 7.0), radius=1.0)
    )

    assert engine.get_entity_counts_by_type() == {
        "BALL": 1,
        "RECTANGLE_OBSTACLE": 1,
        "CIRCLE_OBSTACLE": 1,
    }

    inventory = {entry["id"]: entry for entry in engine.get_inventory_data()}
    assert set(inventory) == {"b1"}
    assert np.allclose(
        inventory["b1"]["position"], (5.0, 5.0, 5.0), rtol=RTOL, atol=ATOL
    )

    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["b1"]["render_type"] == "sphere"
    assert render["r1"]["render_type"] == "box"
    assert render["r1"]["depth"] == 1.5
    assert render["c1"]["render_type"] == "sphere_static"


def test_2d_entities_rejected_by_3d_engine():
    # Silently accepted today ((N,2) storage fits 2D vectors) — must be
    # ValueError with nothing leaking into the engine.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    with pytest.raises(ValueError):
        engine.add_entity(_ball("b", (5.0, 5.0), (1.0, 0.0)))
    with pytest.raises(ValueError):
        engine.add_entity(
            RectangleObstacle(
                entity_id="r", position=(5.0, 5.0), width=2.0, height=1.0
            )
        )
    with pytest.raises(ValueError):
        engine.add_entity(
            CircleObstacle(entity_id="c", position=(7.0, 7.0), radius=1.0)
        )
    assert engine.get_entity_counts_by_type() == {}
    assert engine.get_inventory_data() == []


def test_3d_positioned_obstacles_rejected_by_2d_engine():
    # Silently accepted today (obstacle positions never hit the storage
    # broadcast) — a 2D-visible new validation per §5.3.5.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    with pytest.raises(ValueError):
        engine.add_entity(
            CircleObstacle(entity_id="c", position=(7.0, 7.0, 7.0), radius=1.0)
        )
    with pytest.raises(ValueError):
        engine.add_entity(
            RectangleObstacle(
                entity_id="r", position=(5.0, 5.0, 5.0), width=2.0, height=1.0
            )
        )
    assert engine.get_entity_counts_by_type() == {}
    assert engine.get_render_data() == []


def test_ball_constructor_rejects_invalid_vectors():
    kwargs = dict(radius=0.5, mass=1.0, restitution=1.0, entity_id="b")
    invalid = [
        ((5.0, 5.0), (0.0, 0.0, 0.0)),  # pos/vel length mismatch
        ((5.0, 5.0), (1.0, 2.0, 3.0)),  # mismatch, other direction
        ((5.0,), (0.0,)),  # length 1
        ((1.0, 2.0, 3.0, 4.0), (0.0, 0.0, 0.0, 0.0)),  # length 4
    ]
    for position, velocity in invalid:
        with pytest.raises(ValueError):
            Ball(position=position, velocity=velocity, **kwargs)


def test_circle_obstacle_constructor_rejects_invalid_position():
    for position in [(7.0,), (7.0, 7.0, 7.0, 7.0)]:
        with pytest.raises(ValueError):
            CircleObstacle(entity_id="c", position=position, radius=1.0)


def test_rectangle_obstacle_constructor_rejects_invalid_position():
    for position in [(5.0,), (5.0, 5.0, 5.0, 5.0)]:
        with pytest.raises(ValueError):
            RectangleObstacle(
                entity_id="r", position=position, width=2.0, height=1.0
            )


def test_rectangle_obstacle_depth_rules():
    # Explicit depth=None is VALID for a 2D rectangle (spec signature
    # `depth: float | None = None`) — red today: no depth kwarg exists.
    RectangleObstacle(
        entity_id="r", position=(5.0, 5.0), width=2.0, height=1.0, depth=None
    )

    # 2D position + a depth value -> ValueError (today: TypeError).
    with pytest.raises(ValueError):
        RectangleObstacle(
            entity_id="r", position=(5.0, 5.0), width=2.0, height=1.0, depth=1.5
        )

    # 3D position without depth -> ValueError (today: silently constructs).
    with pytest.raises(ValueError):
        RectangleObstacle(
            entity_id="r", position=(5.0, 5.0, 5.0), width=2.0, height=1.0
        )

    # 3D position with invalid depth -> ValueError (today: TypeError).
    for depth in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            RectangleObstacle(
                entity_id="r",
                position=(5.0, 5.0, 5.0),
                width=2.0,
                height=1.0,
                depth=depth,
            )


def test_duplicate_id_add_entity_raises_valueerror():
    # §5.1.2/§7 new rule: today the duplicate silently appends a second row
    # (probe: counts {"BALL": 2}, inventory length 2). Must raise ValueError
    # and leave the first entity untouched.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("dup", (5.0, 5.0), (0.0, 0.0)))
    with pytest.raises(ValueError):
        engine.add_entity(_ball("dup", (6.0, 6.0), (0.0, 0.0)))
    assert len(engine.get_inventory_data()) == 1
    state = {entry["id"]: entry for entry in engine.get_inventory_data()}
    assert np.allclose(state["dup"]["position"], (5.0, 5.0), rtol=RTOL, atol=ATOL)


def test_unsupported_entity_type_raises_valueerror():
    # Today: AttributeError ('Dummy' object has no attribute 'id') — must be
    # ValueError in BOTH dimensions (§5.3.5 "unsupported types").
    class _NotAnEntity:
        pass

    for bounds in (BOUNDS_2D, BOUNDS_3D):
        engine = NumpyPhysicsEngine(bounds=bounds)
        for bad in (_NotAnEntity(), None):
            with pytest.raises(ValueError):
                engine.add_entity(bad)
        assert engine.get_entity_counts_by_type() == {}


# ---------------------------------------------------------------------------
# Editing round-trip (§5.3.4) — GREEN today except the quirks pinned red
# below (probe-frozen details in the module docstring).
# ---------------------------------------------------------------------------


def test_ball_editing_round_trip_2d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        Ball(
            entity_id="b1",
            position=np.array([2.0, 3.0]),
            velocity=np.array([0.5, -1.0]),
            radius=0.5,
            mass=2.0,
            restitution=0.8,
            drag_coefficient=0.3,
            friction_coefficient=0.4,
            color=(10, 20, 30),
        )
    )

    obj = engine.get_entity_for_editing("b1")
    assert isinstance(obj, Ball)
    assert np.allclose(obj.position, (2.0, 3.0), rtol=RTOL, atol=ATOL)
    assert np.allclose(obj.velocity, (0.5, -1.0), rtol=RTOL, atol=ATOL)
    assert obj.radius == 0.5
    assert obj.mass == 2.0
    assert obj.restitution == 0.8
    assert obj.drag_coefficient == 0.3
    assert obj.friction_coefficient == 0.4
    assert tuple(obj.color) == (10, 20, 30)

    obj.position = np.array([3.0, 4.0])
    obj.velocity = np.array([1.0, 0.5])
    obj.radius = 1.0
    obj.mass = 3.0
    obj.restitution = 0.5
    obj.friction_coefficient = 0.6
    obj.color = (1, 2, 3)
    assert engine.update_entity_from_object(obj) is True

    state = {entry["id"]: entry for entry in engine.get_inventory_data()}["b1"]
    assert np.allclose(state["position"], (3.0, 4.0), rtol=RTOL, atol=ATOL)
    assert np.allclose(state["velocity"], (1.0, 0.5), rtol=RTOL, atol=ATOL)
    assert state["radius"] == 1.0
    assert state["mass"] == 3.0
    assert state["restitution"] == 0.5

    reread = engine.get_entity_for_editing("b1")
    assert reread.friction_coefficient == 0.6
    assert tuple(reread.color) == (1, 2, 3)
    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert tuple(render["b1"]["color"]) == (1, 2, 3)


def test_obstacle_editing_round_trip_2d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        RectangleObstacle(entity_id="r1", position=(5.0, 5.0), width=2.0, height=1.0)
    )
    engine.add_entity(CircleObstacle(entity_id="c1", position=(7.0, 7.0), radius=1.0))

    rect = engine.get_entity_for_editing("r1")
    assert isinstance(rect, RectangleObstacle)
    assert np.allclose(rect.position, (5.0, 5.0), rtol=RTOL, atol=ATOL)
    assert rect.width == 2.0
    assert rect.height == 1.0
    rect.width = 3.0
    assert engine.update_entity_from_object(rect) is True
    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["r1"]["width"] == 3.0
    assert render["r1"]["height"] == 1.0

    circle = engine.get_entity_for_editing("c1")
    assert isinstance(circle, CircleObstacle)
    assert circle.radius == 1.0
    circle.radius = 2.0
    assert engine.update_entity_from_object(circle) is True
    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["c1"]["radius"] == 2.0


def test_unknown_id_editing_contract_2d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (0.0, 0.0)))
    assert engine.get_entity_for_editing("ghost") is None
    ghost = _ball("ghost", (1.0, 1.0), (0.0, 0.0))
    assert engine.update_entity_from_object(ghost) is False


def test_radius_edit_updates_cross_sectional_area_2d():
    # §5.3.4: cross-section follows the edited radius. Verified behaviorally:
    # linear drag F = C_D * A * v with A = pi * r^2 — after editing r 0.5->1.0
    # |F| = 0.47 * pi * 3 = 4.4296... (a stale area would give 1.1074).
    # Probe-frozen: the engine already recomputes the cross-section today.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        Ball(
            entity_id="b1",
            position=np.array([5.0, 5.0]),
            velocity=np.array([3.0, 0.0]),
            radius=0.5,
            mass=1.0,
            restitution=1.0,
            drag_coefficient=0.47,
        )
    )
    engine.add_force(DragForce(linear=True))

    obj = engine.get_entity_for_editing("b1")
    obj.radius = 1.0
    assert engine.update_entity_from_object(obj) is True
    engine.step(DT)

    state = {entry["id"]: entry for entry in engine.get_inventory_data()}["b1"]
    applied = state["applied_forces"]
    assert len(applied) == 1
    expected = 0.47 * np.pi * 1.0**2 * 3.0
    assert np.isclose(applied[0]["magnitude"], expected, rtol=RTOL, atol=ATOL)
    assert np.allclose(applied[0]["vector"], (-expected, 0.0), rtol=RTOL, atol=ATOL)


def test_update_rejects_wrong_dimension_position_2d():
    # Today the ValueError comes from the (3,)->(2,) storage broadcast inside
    # update; per §5.3.5/§6 it must remain a ValueError (never silently
    # truncate) and leave the stored state untouched.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (0.0, 0.0)))
    obj = engine.get_entity_for_editing("b1")
    obj.position = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        engine.update_entity_from_object(obj)
    state = {entry["id"]: entry for entry in engine.get_inventory_data()}["b1"]
    assert np.allclose(state["position"], (5.0, 5.0), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Editing round-trip (§5.3.4) — RED today: missing setter / missing depth
# attribute / 3D twins.
# ---------------------------------------------------------------------------


def test_drag_coefficient_is_settable_and_round_trips():
    # §5.3.4: drag_coefficient (stored `_drag_coeffs`) must round-trip.
    # Today Ball.drag_coefficient is a read-only property (no setter) — red
    # until the implementation adds one.
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(_ball("b1", (5.0, 5.0), (0.0, 0.0)))
    obj = engine.get_entity_for_editing("b1")
    obj.drag_coefficient = 0.94
    assert engine.update_entity_from_object(obj) is True
    assert engine.get_entity_for_editing("b1").drag_coefficient == 0.94


def test_2d_rectangle_editing_object_has_depth_none():
    # §5.3.4: in 2D the editing object has `depth is None` — today the
    # attribute does not exist at all (AttributeError).
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_entity(
        RectangleObstacle(entity_id="r1", position=(5.0, 5.0), width=2.0, height=1.0)
    )
    obj = engine.get_entity_for_editing("r1")
    assert obj.depth is None


def test_ball_editing_round_trip_3d():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        Ball(
            entity_id="b1",
            position=np.array([2.0, 3.0, 4.0]),
            velocity=np.array([0.5, -1.0, 0.25]),
            radius=0.5,
            mass=2.0,
            restitution=0.8,
            drag_coefficient=0.3,
            friction_coefficient=0.4,
            color=(10, 20, 30),
        )
    )
    obj = engine.get_entity_for_editing("b1")
    assert isinstance(obj, Ball)
    assert np.allclose(obj.position, (2.0, 3.0, 4.0), rtol=RTOL, atol=ATOL)
    assert np.allclose(obj.velocity, (0.5, -1.0, 0.25), rtol=RTOL, atol=ATOL)
    assert obj.drag_coefficient == 0.3

    obj.position = np.array([3.0, 4.0, 5.0])
    obj.velocity = np.array([1.0, 0.5, 0.25])
    obj.radius = 1.0
    assert engine.update_entity_from_object(obj) is True

    state = {entry["id"]: entry for entry in engine.get_inventory_data()}["b1"]
    assert np.allclose(state["position"], (3.0, 4.0, 5.0), rtol=RTOL, atol=ATOL)
    assert np.allclose(state["velocity"], (1.0, 0.5, 0.25), rtol=RTOL, atol=ATOL)
    assert state["radius"] == 1.0


def test_obstacle_editing_round_trip_3d_with_depth():
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_entity(
        RectangleObstacle(
            entity_id="r1",
            position=(5.0, 5.0, 5.0),
            width=2.0,
            height=1.0,
            depth=1.5,
        )
    )
    engine.add_entity(
        CircleObstacle(entity_id="c1", position=(7.0, 7.0, 7.0), radius=1.0)
    )

    rect = engine.get_entity_for_editing("r1")
    assert rect.depth == 1.5
    rect.depth = 2.5
    assert engine.update_entity_from_object(rect) is True
    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["r1"]["depth"] == 2.5
    assert engine.get_entity_for_editing("r1").depth == 2.5

    circle = engine.get_entity_for_editing("c1")
    circle.radius = 2.0
    assert engine.update_entity_from_object(circle) is True
    render = {entry["id"]: entry for entry in engine.get_render_data()}
    assert render["c1"]["radius"] == 2.0
