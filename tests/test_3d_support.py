"""Comprehensive tests for 3D physics engine support, ball rotations, validation, and UI/rendering."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from physics_sim import (
    Ball,
    CentralGravityForce,
    CircleObstacle,
    DragForce,
    Entity,
    ExplosionImpulseForce,
    LinearGravityForce,
    NumpyPhysicsEngine,
    PairwiseDistancePBDForce,
    RectangleObstacle,
    SpringTetherPBDForce,
    VortexForce,
    WireConstraintPBDForce,
)
from physics_sim.engines.numpy_engine import broadphase_mixin


# ==============================================================================
# 1. Engine Bounds & Dimensions Contract
# ==============================================================================


def test_engine_dimensions_2d_and_3d():
    eng2 = NumpyPhysicsEngine(bounds=(20.0, 15.0))
    assert eng2.dimensions == 2
    assert isinstance(eng2.dimensions, int)
    assert eng2.bounds == (20.0, 15.0)

    eng3 = NumpyPhysicsEngine(bounds=(20.0, 15.0, 10.0))
    assert eng3.dimensions == 3
    assert isinstance(eng3.dimensions, int)
    assert eng3.bounds == (20.0, 15.0, 10.0)

    # Read-only attribute check
    with pytest.raises(AttributeError):
        eng2.dimensions = 3  # type: ignore[misc]
    with pytest.raises(AttributeError):
        eng3.dimensions = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_bounds",
    [
        (),
        (10.0,),
        (10.0, 10.0, 10.0, 10.0),
        (0.0, 10.0),
        (10.0, -1.0),
        (10.0, 10.0, 0.0),
        (10.0, 10.0, -5.0),
        (float("nan"), 10.0),
        (10.0, float("inf")),
        (10.0, 10.0, float("-inf")),
        None,
        "123",
        (True, 10.0),
        (10.0, False, 10.0),
    ],
)
def test_engine_invalid_bounds_raises_value_error(bad_bounds):
    with pytest.raises(ValueError):
        NumpyPhysicsEngine(bounds=bad_bounds)  # type: ignore[arg-type]


# ==============================================================================
# 2. Step No-op for dt <= 0 or Non-finite dt (Bit-Exact Unchanged)
# ==============================================================================


@pytest.mark.parametrize("dims,bounds", [(2, (20.0, 15.0)), (3, (20.0, 15.0, 12.0))])
@pytest.mark.parametrize(
    "bad_dt",
    [0.0, -0.0, -1e-6, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_step_invalid_dt_is_silent_bit_exact_noop(dims, bounds, bad_dt):
    engine = NumpyPhysicsEngine(bounds=bounds)
    engine.add_force(LinearGravityForce())
    pos0 = np.arange(1.0, 1.0 + dims, dtype=np.float64) + 2.0
    vel0 = np.arange(1.0, 1.0 + dims, dtype=np.float64) * 3.14159
    omega0 = 2.5 if dims == 2 else np.array([1.0, -2.0, 0.5], dtype=np.float64)
    ball = Ball(
        position=pos0.copy(),
        velocity=vel0.copy(),
        enable_rotation=True,
        angular_velocity=omega0,
    )
    engine.add_entity(ball)

    pos_before = engine._positions[:1].copy()
    vel_before = engine._velocities[:1].copy()
    orient_before = engine._orientations[:1].copy()
    omega_before = engine._angular_velocities[:1].copy()

    # Must not raise
    engine.step(bad_dt)

    assert np.array_equal(engine._positions[:1], pos_before)
    assert np.array_equal(engine._velocities[:1], vel_before)
    assert np.array_equal(engine._orientations[:1], orient_before)
    assert np.array_equal(engine._angular_velocities[:1], omega_before)


# ==============================================================================
# 3. Entity Constructors, Depth Rules, Duplicate IDs, Compatibility Validation
# ==============================================================================


def test_entity_constructor_validations():
    # Invalid Ball dimensions
    with pytest.raises(ValueError):
        Ball(position=np.array([1.0]), velocity=np.array([0.0]))
    with pytest.raises(ValueError):
        Ball(position=np.array([1.0, 2.0, 3.0, 4.0]), velocity=np.array([0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        Ball(position=np.array([1.0, 2.0]), velocity=np.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        Ball(position=np.array([1.0, float("nan")]), velocity=np.array([0.0, 0.0]))

    # Invalid Ball angular_velocity / orientation dimensions
    with pytest.raises(ValueError):
        Ball(
            position=np.array([1.0, 2.0]),
            velocity=np.array([0.0, 0.0]),
            angular_velocity=np.array([0.0, 0.0, 1.0]),
        )
    with pytest.raises(ValueError):
        Ball(
            position=np.array([1.0, 2.0, 3.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            angular_velocity=1.5,
        )
    with pytest.raises(ValueError):
        Ball(
            position=np.array([1.0, 2.0, 3.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([1.0, 2.0]),
        )
    with pytest.raises(ValueError):
        Ball(
            position=np.array([1.0, 2.0, 3.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            orientation=0.5,
        )

    # CircleObstacle invalid vectors
    with pytest.raises(ValueError):
        CircleObstacle(position=np.array([1.0]), radius=0.5)
    with pytest.raises(ValueError):
        CircleObstacle(position=np.array([1.0, 2.0, 3.0, 4.0]), radius=0.5)

    # RectangleObstacle depth rules at construction
    r2 = RectangleObstacle(position=np.array([1.0, 2.0]), width=2.0, height=1.0)
    assert r2.depth is None

    with pytest.raises(ValueError):
        RectangleObstacle(position=np.array([1.0, 2.0]), width=2.0, height=1.0, depth=1.0)

    r3 = RectangleObstacle(position=np.array([1.0, 2.0, 3.0]), width=2.0, height=1.0, depth=1.5)
    assert r3.depth == 1.5

    for bad_depth in (None, 0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            RectangleObstacle(
                position=np.array([1.0, 2.0, 3.0]),
                width=2.0,
                height=1.0,
                depth=bad_depth,  # type: ignore[arg-type]
            )


def test_add_entity_validation_and_duplicate_id():
    eng2 = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    eng3 = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))

    b2 = Ball(np.array([2.0, 2.0]), np.array([0.0, 0.0]), entity_id="same_id")
    b3 = Ball(np.array([2.0, 2.0, 2.0]), np.array([0.0, 0.0, 0.0]), entity_id="b3")
    c3 = CircleObstacle(np.array([5.0, 5.0, 5.0]), radius=1.0)
    r3 = RectangleObstacle(np.array([5.0, 5.0, 5.0]), width=1.0, height=1.0, depth=1.0)

    # Dimension mismatch on add_entity
    with pytest.raises(ValueError):
        eng2.add_entity(b3)
    with pytest.raises(ValueError):
        eng2.add_entity(c3)
    with pytest.raises(ValueError):
        eng2.add_entity(r3)
    with pytest.raises(ValueError):
        eng3.add_entity(b2)

    # Post-construction invalid depth mutated before add_entity
    r2_mut = RectangleObstacle(np.array([5.0, 5.0]), width=1.0, height=1.0)
    r2_mut.depth = 2.0
    with pytest.raises(ValueError):
        eng2.add_entity(r2_mut)

    r3_mut = RectangleObstacle(np.array([5.0, 5.0, 5.0]), width=1.0, height=1.0, depth=1.0)
    r3_mut.depth = -0.5
    with pytest.raises(ValueError):
        eng3.add_entity(r3_mut)

    # Unrecognized entity type
    class UnknownEntity(Entity):
        pass

    with pytest.raises(ValueError):
        eng2.add_entity(UnknownEntity())
    with pytest.raises(ValueError):
        eng3.add_entity(UnknownEntity())

    # Duplicate entity ID
    eng2.add_entity(b2)
    b2_dup = Ball(np.array([3.0, 3.0]), np.array([1.0, 0.0]), entity_id="same_id")
    with pytest.raises(ValueError):
        eng2.add_entity(b2_dup)


# ==============================================================================
# 4. Live Entity Editing Round-Trip (2D and 3D)
# ==============================================================================


def test_entity_editing_roundtrip_2d_and_3d():
    # --- 2D ---
    eng2 = NumpyPhysicsEngine(bounds=(20.0, 15.0))
    assert eng2.get_entity_for_editing("unknown") is None
    assert (
        eng2.update_entity_from_object(
            Ball(np.array([1.0, 1.0]), np.array([0.0, 0.0]), entity_id="unknown")
        )
        is False
    )

    b2 = Ball(
        position=np.array([2.0, 3.0]),
        velocity=np.array([1.0, -1.0]),
        radius=0.4,
        mass=2.0,
        color=(10, 20, 30),
        restitution=0.8,
        drag_coefficient=0.5,
        friction_coefficient=0.3,
        enable_rotation=True,
        angular_velocity=1.5,
        orientation=0.7,
        entity_id="ball2d",
    )
    r2 = RectangleObstacle(
        position=np.array([5.0, 6.0]),
        width=2.0,
        height=1.0,
        color=(40, 50, 60),
        friction_coefficient=0.25,
        entity_id="rect2d",
    )
    c2 = CircleObstacle(
        position=np.array([8.0, 9.0]),
        radius=1.2,
        color=(70, 80, 90),
        friction_coefficient=0.35,
        entity_id="circ2d",
    )
    eng2.add_entity(b2)
    eng2.add_entity(r2)
    eng2.add_entity(c2)

    eb2 = eng2.get_entity_for_editing("ball2d")
    assert isinstance(eb2, Ball)
    assert np.allclose(eb2.position, [2.0, 3.0])
    assert eb2.enable_rotation is True
    assert math.isclose(eb2.angular_velocity, 1.5)
    assert math.isclose(eb2.orientation, 0.7)

    eb2.position = np.array([4.0, 5.0])
    eb2.velocity = np.array([-2.0, 3.0])
    eb2.radius = 0.75
    eb2.mass = 4.5
    eb2.color = (111, 122, 133)
    eb2.restitution = 0.65
    eb2.drag_coefficient = 0.33
    eb2.friction_coefficient = 0.6
    eb2.enable_rotation = False
    eb2.angular_velocity = -2.25
    eb2.orientation = 1.25
    assert eng2.update_entity_from_object(eb2) is True

    eb2_after = eng2.get_entity_for_editing("ball2d")
    assert isinstance(eb2_after, Ball)
    assert np.allclose(eb2_after.position, [4.0, 5.0])
    assert np.allclose(eb2_after.velocity, [-2.0, 3.0])
    assert math.isclose(eb2_after.radius, 0.75)
    assert math.isclose(eb2_after.mass, 4.5)
    assert eb2_after.color == (111, 122, 133)
    assert math.isclose(eb2_after.restitution, 0.65)
    assert math.isclose(eb2_after.drag_coefficient, 0.33)
    assert math.isclose(eb2_after.friction_coefficient, 0.6)
    assert eb2_after.enable_rotation is False
    assert math.isclose(eb2_after.angular_velocity, -2.25)
    assert math.isclose(eb2_after.orientation, 1.25)

    er2 = eng2.get_entity_for_editing("rect2d")
    assert isinstance(er2, RectangleObstacle)
    assert er2.depth is None
    er2.position = np.array([6.0, 7.0])
    er2.width = 3.5
    er2.height = 1.5
    er2.color = (1, 2, 3)
    er2.friction_coefficient = 0.8
    assert eng2.update_entity_from_object(er2) is True
    assert eng2._type_properties[eng2._entity_types[1]]["depth"][1] is None

    # Dimension mismatch on update must raise ValueError
    er2_bad = eng2.get_entity_for_editing("rect2d")
    assert er2_bad is not None
    er2_bad.depth = 1.0
    with pytest.raises(ValueError):
        eng2.update_entity_from_object(er2_bad)

    eb2_bad = eng2.get_entity_for_editing("ball2d")
    assert eb2_bad is not None
    eb2_bad.position = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        eng2.update_entity_from_object(eb2_bad)

    # --- 3D ---
    eng3 = NumpyPhysicsEngine(bounds=(20.0, 15.0, 12.0))
    b3 = Ball(
        position=np.array([2.0, 3.0, 4.0]),
        velocity=np.array([1.0, -1.0, 0.5]),
        radius=0.5,
        mass=3.0,
        enable_rotation=True,
        angular_velocity=np.array([0.1, 0.2, 0.3]),
        orientation=np.array([0.4, 0.5, 0.6]),
        entity_id="ball3d",
    )
    r3 = RectangleObstacle(
        position=np.array([5.0, 6.0, 7.0]),
        width=2.0,
        height=1.0,
        depth=3.0,
        color=(10, 20, 30),
        friction_coefficient=0.4,
        entity_id="rect3d",
    )
    c3 = CircleObstacle(
        position=np.array([9.0, 8.0, 5.0]),
        radius=1.1,
        color=(90, 80, 70),
        friction_coefficient=0.55,
        entity_id="circ3d",
    )
    eng3.add_entity(b3)
    eng3.add_entity(r3)
    eng3.add_entity(c3)

    eb3 = eng3.get_entity_for_editing("ball3d")
    assert isinstance(eb3, Ball)
    eb3.position = np.array([3.0, 4.0, 5.0])
    eb3.velocity = np.array([0.0, 2.0, -1.0])
    eb3.angular_velocity = np.array([1.0, 2.0, 3.0])
    eb3.orientation = np.array([-0.1, -0.2, -0.3])
    assert eng3.update_entity_from_object(eb3) is True
    eb3_after = eng3.get_entity_for_editing("ball3d")
    assert np.allclose(eb3_after.angular_velocity, [1.0, 2.0, 3.0])
    assert np.allclose(eb3_after.orientation, [-0.1, -0.2, -0.3])

    er3 = eng3.get_entity_for_editing("rect3d")
    assert isinstance(er3, RectangleObstacle)
    assert math.isclose(er3.depth, 3.0)
    er3.depth = 4.25
    er3.width = 2.5
    er3.height = 1.75
    er3.position = np.array([6.0, 6.5, 7.5])
    assert eng3.update_entity_from_object(er3) is True
    er3_after = eng3.get_entity_for_editing("rect3d")
    assert math.isclose(er3_after.depth, 4.25)
    assert np.allclose(er3_after.position, [6.0, 6.5, 7.5])

    ec3 = eng3.get_entity_for_editing("circ3d")
    assert isinstance(ec3, CircleObstacle)
    ec3.radius = 1.6
    ec3.position = np.array([10.0, 7.0, 4.0])
    ec3.friction_coefficient = 0.7
    assert eng3.update_entity_from_object(ec3) is True
    ec3_after = eng3.get_entity_for_editing("circ3d")
    assert math.isclose(ec3_after.radius, 1.6)
    assert math.isclose(ec3_after.friction_coefficient, 0.7)


# ==============================================================================
# 5. Naming & Data Export (d-tuples)
# ==============================================================================


def test_naming_and_data_export_2d_vs_3d():
    eng2 = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    eng2.add_force(LinearGravityForce())
    eng2.add_entity(Ball(np.array([2.0, 3.0]), np.array([1.0, 2.0]), entity_id="b"))
    eng2.add_entity(RectangleObstacle(np.array([5.0, 5.0]), 2.0, 1.0, entity_id="r"))
    eng2.add_entity(CircleObstacle(np.array([7.0, 7.0]), 0.5, entity_id="c"))
    eng2.step(0.01)

    rd2 = {item["id"]: item for item in eng2.get_render_data()}
    assert rd2["b"]["render_type"] == "circle"
    assert rd2["r"]["render_type"] == "rectangle"
    assert rd2["c"]["render_type"] == "circle_static"
    for item in rd2.values():
        assert isinstance(item["position"], tuple) and len(item["position"]) == 2

    inv2 = eng2.get_inventory_data()
    assert len(inv2) == 1
    assert len(inv2[0]["position"]) == 2
    assert len(inv2[0]["velocity"]) == 2
    assert len(inv2[0]["acceleration"]) == 2
    assert len(inv2[0]["applied_forces"][0]["vector"]) == 2

    eng3 = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    eng3.add_force(LinearGravityForce())
    eng3.add_entity(
        Ball(np.array([2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0]), entity_id="b")
    )
    eng3.add_entity(
        RectangleObstacle(
            np.array([5.0, 5.0, 5.0]), 2.0, 1.0, depth=1.5, entity_id="r"
        )
    )
    eng3.add_entity(CircleObstacle(np.array([7.0, 7.0, 7.0]), 0.5, entity_id="c"))
    eng3.step(0.01)

    rd3 = {item["id"]: item for item in eng3.get_render_data()}
    assert rd3["b"]["render_type"] == "sphere"
    assert rd3["r"]["render_type"] == "box"
    assert math.isclose(rd3["r"]["depth"], 1.5)
    assert rd3["c"]["render_type"] == "sphere_static"
    for item in rd3.values():
        assert isinstance(item["position"], tuple) and len(item["position"]) == 3

    inv3 = eng3.get_inventory_data()
    assert len(inv3) == 1
    assert isinstance(inv3[0]["position"], tuple) and len(inv3[0]["position"]) == 3
    assert isinstance(inv3[0]["velocity"], tuple) and len(inv3[0]["velocity"]) == 3
    assert isinstance(inv3[0]["acceleration"], tuple) and len(inv3[0]["acceleration"]) == 3
    assert len(inv3[0]["applied_forces"][0]["vector"]) == 3


# ==============================================================================
# 6. Ball Rotations, Orientation Integration, Rigid Contact Friction, Boundaries
# ==============================================================================


def test_ball_rotation_disabled_does_not_alter_computations():
    eng_default = NumpyPhysicsEngine(bounds=(20.0, 15.0))
    eng_explicit = NumpyPhysicsEngine(bounds=(20.0, 15.0))
    for eng in (eng_default, eng_explicit):
        eng.add_force(LinearGravityForce())
        eng.add_force(DragForce())

    eng_default.add_entity(
        Ball(np.array([4.0, 5.0]), np.array([6.0, 2.0]), radius=0.5, mass=1.5, entity_id="a")
    )
    eng_default.add_entity(
        Ball(np.array([6.0, 5.3]), np.array([-4.0, 1.0]), radius=0.5, mass=1.0, entity_id="b")
    )

    eng_explicit.add_entity(
        Ball(
            np.array([4.0, 5.0]),
            np.array([6.0, 2.0]),
            radius=0.5,
            mass=1.5,
            enable_rotation=False,
            entity_id="a",
        )
    )
    eng_explicit.add_entity(
        Ball(
            np.array([6.0, 5.3]),
            np.array([-4.0, 1.0]),
            radius=0.5,
            mass=1.0,
            enable_rotation=False,
            entity_id="b",
        )
    )

    for _ in range(120):
        eng_default.step(1.0 / 60.0)
        eng_explicit.step(1.0 / 60.0)

    assert np.array_equal(eng_default._positions[:2], eng_explicit._positions[:2])
    assert np.array_equal(eng_default._velocities[:2], eng_explicit._velocities[:2])
    assert eng_default.get_energies() == eng_explicit.get_energies()


def test_orientation_integration_and_boundary_invariance_2d_and_3d():
    # 2D boundary hit must not alter angular_velocity
    eng2 = NumpyPhysicsEngine(bounds=(5.0, 5.0))
    b2 = Ball(
        position=np.array([0.6, 2.5]),
        velocity=np.array([-10.0, 3.0]),
        radius=0.5,
        enable_rotation=True,
        angular_velocity=4.0,
        orientation=1.0,
        entity_id="b2",
    )
    eng2.add_entity(b2)
    dt = 0.05
    for _ in range(10):
        eng2.step(dt)
    eb2 = eng2.get_entity_for_editing("b2")
    assert math.isclose(eb2.angular_velocity, 4.0)
    assert math.isclose(eb2.orientation, 1.0 + 4.0 * 10 * dt, rel_tol=1e-12)

    # 3D boundary hits on all 3 axes must not alter angular_velocity
    eng3 = NumpyPhysicsEngine(bounds=(4.0, 4.0, 4.0))
    omega3 = np.array([1.5, -2.5, 3.5], dtype=np.float64)
    orient0 = np.array([0.2, -0.4, 0.6], dtype=np.float64)
    b3 = Ball(
        position=np.array([0.6, 3.4, 0.6]),
        velocity=np.array([-12.0, 11.0, -10.0]),
        radius=0.5,
        enable_rotation=True,
        angular_velocity=omega3.copy(),
        orientation=orient0.copy(),
        entity_id="b3",
    )
    eng3.add_entity(b3)
    for _ in range(15):
        eng3.step(dt)
    eb3 = eng3.get_entity_for_editing("b3")
    assert np.allclose(eb3.angular_velocity, omega3)
    assert np.allclose(eb3.orientation, orient0 + omega3 * (15 * dt))


def test_rigid_contact_friction_drives_slip_to_zero_solid_sphere():
    """Verify I = 2/5 m r^2: sliding sphere hitting high-friction box reaches v_x' = 5/7 v_x and zero slip."""
    eng3 = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    box = RectangleObstacle(
        position=np.array([10.0, 10.0, 2.0]),
        width=10.0,
        height=10.0,
        depth=2.0,  # top face at z = 3.0
        friction_coefficient=1.0,
    )
    # Ball center at z = 3.45 (overlapping top face z = 3.0 by 0.05 with radius 0.5)
    # Moving +X at 7.0 m/s and downward -Z at -10.0 m/s so mu * J_n is large enough for no-slip
    ball = Ball(
        position=np.array([10.0, 10.0, 3.45]),
        velocity=np.array([7.0, 0.0, -10.0]),
        radius=0.5,
        mass=2.0,
        restitution=1.0,
        friction_coefficient=1.0,
        enable_rotation=True,
        angular_velocity=np.zeros(3),
        entity_id="sphere",
    )
    eng3.add_entity(box)
    eng3.add_entity(ball)

    eng3.step(1e-4)

    eb = eng3.get_entity_for_editing("sphere")
    # Solid sphere rolling transition: v_x' = (5/7) * 7.0 = 5.0
    assert math.isclose(eb.velocity[0], 5.0, rel_tol=1e-4, abs_tol=1e-3)
    # Contact point relative to center is r_c = (0, 0, -0.5); v_c,x = v_x - 0.5 * omega_y == 0 => omega_y = +10.0
    r_c = np.array([0.0, 0.0, -0.5])
    v_contact = eb.velocity + np.cross(eb.angular_velocity, r_c)
    # Tangential slip in XY plane must be driven to ~0
    assert abs(v_contact[0]) < 1e-6
    assert abs(v_contact[1]) < 1e-6


def test_ball_ball_rotational_collision_2d_and_3d():
    # Two balls in 2D: glancing collision induces opposite-sense/matching-gear angular velocities
    eng2 = NumpyPhysicsEngine(bounds=(20.0, 20.0))
    b1 = Ball(
        position=np.array([5.0, 5.0]),
        velocity=np.array([5.0, 3.0]),
        radius=0.5,
        mass=1.0,
        friction_coefficient=0.8,
        enable_rotation=True,
        entity_id="b1",
    )
    b2 = Ball(
        position=np.array([5.9, 5.0]),
        velocity=np.array([-5.0, -3.0]),
        radius=0.5,
        mass=1.0,
        friction_coefficient=0.8,
        enable_rotation=True,
        entity_id="b2",
    )
    eng2.add_entity(b1)
    eng2.add_entity(b2)
    ke_before = eng2.get_energies()["kinetic"]
    eng2.step(1e-4)
    ke_after = eng2.get_energies()["kinetic"]
    eb1 = eng2.get_entity_for_editing("b1")
    eb2 = eng2.get_entity_for_editing("b2")
    assert abs(eb1.angular_velocity) > 0.1
    assert abs(eb2.angular_velocity) > 0.1
    # Total linear momentum conserved (initially 0)
    assert np.allclose(eb1.velocity + eb2.velocity, [0.0, 0.0], atol=1e-10)
    # Friction cannot create energy
    assert ke_after <= ke_before + 1e-9

    # 3D spinning sphere hitting stationary sphere head-on transfers tangential velocity & spin
    eng3 = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    s1 = Ball(
        position=np.array([5.0, 5.0, 5.0]),
        velocity=np.array([6.0, 0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        friction_coefficient=0.9,
        enable_rotation=True,
        angular_velocity=np.array([0.0, 0.0, 12.0]),
        entity_id="s1",
    )
    s2 = Ball(
        position=np.array([5.9, 5.0, 5.0]),
        velocity=np.array([0.0, 0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        friction_coefficient=0.9,
        enable_rotation=True,
        angular_velocity=np.zeros(3),
        entity_id="s2",
    )
    eng3.add_entity(s1)
    eng3.add_entity(s2)
    p_before = s1.velocity.copy() + s2.velocity.copy()
    ke3_before = eng3.get_energies()["kinetic"]
    eng3.step(1e-4)
    ke3_after = eng3.get_energies()["kinetic"]
    es1 = eng3.get_entity_for_editing("s1")
    es2 = eng3.get_entity_for_editing("s2")
    assert abs(es2.velocity[1]) > 0.05
    assert abs(es2.angular_velocity[2]) > 0.1
    assert np.allclose(es1.velocity + es2.velocity, p_before, atol=1e-3)
    assert ke3_after <= ke3_before + 1e-6


# ==============================================================================
# 7. Forces, Potential Energy, Vortex Axis, PBD Constraints & Mismatch Errors
# ==============================================================================


def test_linear_gravity_default_and_potential_energy_3d():
    eng3 = NumpyPhysicsEngine(bounds=(10.0, 10.0, 20.0))
    eng3.add_force(LinearGravityForce(acceleration=None))
    ball = Ball(
        position=np.array([3.0, 4.0, 10.0]),
        velocity=np.zeros(3),
        mass=2.0,
        entity_id="b",
    )
    eng3.add_entity(ball)

    energies = eng3.get_energies()
    assert math.isclose(energies["potential"], 2.0 * 9.81 * 10.0, rel_tol=1e-12)

    dt = 0.1
    eng3.step(dt)
    eb = eng3.get_entity_for_editing("b")
    assert np.allclose(eb.velocity, [0.0, 0.0, -9.81 * dt])


def test_vortex_force_axis_validation_and_3d_cross_product():
    # Invalid axis must raise ValueError
    for bad_axis in ([0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, float("nan"), 1.0]):
        with pytest.raises(ValueError):
            VortexForce(center=[5.0, 5.0, 5.0], axis=bad_axis)

    vf = VortexForce(center=[0.0, 0.0, 0.0], strength=10.0, falloff=0.0, axis=[0.0, 2.0, 0.0])
    assert np.allclose(vf.axis, [0.0, 2.0, 0.0])
    # Point at r = [3, 0, 0], a_hat = [0, 1, 0] => cross(a_hat, r) = [0, 1, 0] x [3, 0, 0] = [0, 0, -3] -> unit [0, 0, -1]
    pos = np.array([[3.0, 0.0, 0.0]], dtype=np.float64)
    f = vf.apply_force(pos, np.zeros_like(pos), np.ones(1), np.zeros(1, dtype=np.int32), 0.01)
    assert np.allclose(f, [[0.0, 0.0, -10.0]])


def test_all_forces_and_pbd_constraints_in_3d():
    eng3 = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    eng3.add_force(LinearGravityForce(acceleration=np.array([0.0, 0.0, -9.81])))
    eng3.add_force(DragForce(fluid_density=1.2, linear=False))
    eng3.add_force(CentralGravityForce(center=[10.0, 10.0, 10.0], center_mass=50.0, gravitational_constant=1.0))
    eng3.add_force(VortexForce(center=[10.0, 10.0, 10.0], strength=5.0, falloff=1.0, axis=[1.0, 1.0, 1.0]))
    eng3.add_force(ExplosionImpulseForce(center=[10.0, 10.0, 10.0], peak_impulse=20.0, duration=0.2))

    eng3.add_entity(Ball(np.array([12.0, 10.0, 10.0]), np.array([0.0, 2.0, 1.0]), entity_id="b1"))
    eng3.add_entity(Ball(np.array([8.0, 11.0, 9.0]), np.array([1.0, -1.0, 2.0]), entity_id="b2"))

    sample_pts = np.array([[5.0, 5.0, 5.0], [12.0, 12.0, 12.0]], dtype=np.float64)
    frd = eng3.get_forces_render_data(sample_pts)
    assert frd["vector_field"].shape == (2, 3)
    assert len(frd["overlays"]) >= 3

    for _ in range(20):
        eng3.step(1.0 / 60.0)
    assert np.all(np.isfinite(eng3._positions[:2]))
    assert np.isfinite(eng3.get_energies()["total"])

    # WireConstraintPBDForce in 3D keeps entity on sphere of radius R
    eng_wire = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    center = np.array([10.0, 10.0, 10.0])
    eng_wire.add_force(LinearGravityForce())
    eng_wire.add_force(WireConstraintPBDForce(center=center, radius=3.0))
    eng_wire.add_entity(Ball(np.array([13.0, 10.0, 10.0]), np.array([0.0, 4.0, 0.0]), entity_id="w"))
    for _ in range(30):
        eng_wire.step(1.0 / 60.0)
    ew = eng_wire.get_entity_for_editing("w")
    assert math.isclose(float(np.linalg.norm(ew.position - center)), 3.0, rel_tol=1e-6)

    # SpringTetherPBDForce in 3D
    eng_spring = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    eng_spring.add_force(SpringTetherPBDForce(center=center, spring_k=8.0, rest_length=2.5))
    eng_spring.add_entity(Ball(np.array([14.0, 10.0, 10.0]), np.array([0.0, 1.0, 1.0]), entity_id="s"))
    for _ in range(20):
        eng_spring.step(1.0 / 60.0)
    es = eng_spring.get_entity_for_editing("s")
    assert math.isclose(float(np.linalg.norm(es.position - center)), 2.5, rel_tol=1e-6)

    # PairwiseDistancePBDForce in 3D generalizes 2D math across all 3 axes
    eng_pair_2d = NumpyPhysicsEngine(bounds=(20.0, 20.0))
    eng_pair_2d.add_force(PairwiseDistancePBDForce(rest_length=2.0, max_distance=5.0))
    eng_pair_2d.add_entity(Ball(np.array([9.0, 10.0]), np.zeros(2), radius=0.2, entity_id="p1"))
    eng_pair_2d.add_entity(Ball(np.array([10.2, 10.0]), np.zeros(2), radius=0.2, entity_id="p2"))
    eng_pair_2d.step(1.0 / 60.0)
    dist_2d = float(np.linalg.norm(
        eng_pair_2d.get_entity_for_editing("p1").position
        - eng_pair_2d.get_entity_for_editing("p2").position
    ))

    # Same separation along 3D Z-axis and 3D diagonal must produce identical pairwise separation
    eng_pair_3d = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    eng_pair_3d.add_force(PairwiseDistancePBDForce(rest_length=2.0, max_distance=5.0))
    eng_pair_3d.add_entity(Ball(np.array([10.0, 10.0, 9.0]), np.zeros(3), radius=0.2, entity_id="p1"))
    eng_pair_3d.add_entity(Ball(np.array([10.0, 10.0, 10.2]), np.zeros(3), radius=0.2, entity_id="p2"))
    eng_pair_3d.step(1.0 / 60.0)
    ep1 = eng_pair_3d.get_entity_for_editing("p1")
    ep2 = eng_pair_3d.get_entity_for_editing("p2")
    dist_3d = float(np.linalg.norm(ep1.position - ep2.position))
    assert math.isclose(dist_3d, dist_2d, rel_tol=1e-12)
    assert ep1.position[2] < 9.0 and ep2.position[2] > 10.2


def test_force_dimension_mismatch_raises_at_step_and_render_data():
    # 2D force on 3D engine
    for bad_force in [
        LinearGravityForce(acceleration=np.array([0.0, -9.81])),
        CentralGravityForce(center=[5.0, 5.0]),
        VortexForce(center=[5.0, 5.0]),
        ExplosionImpulseForce(center=[5.0, 5.0]),
        SpringTetherPBDForce(center=[5.0, 5.0]),
        WireConstraintPBDForce(center=[5.0, 5.0]),
    ]:
        eng3 = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
        eng3.add_entity(Ball(np.array([5.0, 5.0, 5.0]), np.zeros(3)))
        eng3.add_force(bad_force)
        with pytest.raises(ValueError):
            eng3.step(1.0 / 60.0)
        with pytest.raises(ValueError):
            eng3.get_forces_render_data(np.array([[2.0, 2.0, 2.0]]))

    # Even with 0 entities, first step() after mismatch must raise ValueError
    eng3_empty = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    eng3_empty.add_force(CentralGravityForce(center=[5.0, 5.0]))
    with pytest.raises(ValueError):
        eng3_empty.step(1.0 / 60.0)

    # Wrong sample_points dimension in get_forces_render_data
    eng3_ok = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    eng3_ok.add_force(LinearGravityForce())
    with pytest.raises(ValueError):
        eng3_ok.get_forces_render_data(np.array([[1.0, 2.0]]))


# ==============================================================================
# 8. BVH vs Brute-Force Pairs Exact State Equivalence (2D and 3D)
# ==============================================================================


def _every_pair(tree) -> np.ndarray:
    """Brute-force stand-in for the BVH traversal: pair every collider with every other."""
    n_leaves = int(np.sum(tree.leaf_index >= 0))
    return np.column_stack(np.triu_indices(n_leaves, k=1)).astype(np.int32)


@pytest.mark.parametrize("dims", [2, 3])
def test_bvh_and_brute_force_produce_identical_state(dims: int, monkeypatch):
    rng = np.random.default_rng(12345 + dims)
    bounds = (12.0, 10.0) if dims == 2 else (12.0, 10.0, 9.0)

    eng_bvh = NumpyPhysicsEngine(bounds=bounds)
    eng_brute = NumpyPhysicsEngine(bounds=bounds)

    for eng in (eng_bvh, eng_brute):
        eng.add_force(LinearGravityForce())
        eng.add_force(DragForce(linear=False))
        eng.add_force(VortexForce(center=np.array(bounds) * 0.5, strength=4.0))

    # Add boxes and static spheres
    for idx in range(3):
        pos = np.array([3.0 + idx * 3.0, 4.0] + ([4.0] if dims == 3 else []))
        for eng in (eng_bvh, eng_brute):
            eng.add_entity(
                RectangleObstacle(
                    position=pos.copy(),
                    width=1.2,
                    height=0.8,
                    depth=1.0 if dims == 3 else None,
                    friction_coefficient=0.4,
                    entity_id=f"box_{idx}",
                )
            )
    for idx in range(2):
        pos = np.array([4.5 + idx * 3.0, 7.0] + ([6.0] if dims == 3 else []))
        for eng in (eng_bvh, eng_brute):
            eng.add_entity(
                CircleObstacle(
                    position=pos.copy(),
                    radius=0.7,
                    friction_coefficient=0.3,
                    entity_id=f"sphere_obs_{idx}",
                )
            )

    # Add dynamic balls (mix of rotating and non-rotating, including overlapping pairs)
    for idx in range(12):
        pos = rng.uniform(1.0, np.array(bounds) - 1.0)
        vel = rng.uniform(-6.0, 6.0, size=(dims,))
        rot = bool(idx % 2 == 0)
        omega = float(rng.uniform(-5, 5)) if dims == 2 else rng.uniform(-5, 5, size=(3,))
        for eng in (eng_bvh, eng_brute):
            eng.add_entity(
                Ball(
                    position=pos.copy(),
                    velocity=vel.copy(),
                    radius=0.45,
                    mass=1.0 + 0.2 * idx,
                    restitution=0.85,
                    friction_coefficient=0.5,
                    enable_rotation=rot,
                    angular_velocity=omega.copy() if isinstance(omega, np.ndarray) else omega,
                    entity_id=f"ball_{idx}",
                )
            )

    dt = 1.0 / 60.0
    for _ in range(120):
        eng_bvh.step(dt)
    monkeypatch.setattr(broadphase_mixin, "enumerate_overlapping_pairs", _every_pair)
    for _ in range(120):
        eng_brute.step(dt)

    n = eng_bvh._n_entities
    assert np.allclose(eng_bvh._positions[:n], eng_brute._positions[:n], atol=1e-12, rtol=1e-12)
    assert np.allclose(eng_bvh._velocities[:n], eng_brute._velocities[:n], atol=1e-12, rtol=1e-12)
    assert np.allclose(
        eng_bvh._angular_velocities[:n], eng_brute._angular_velocities[:n], atol=1e-12, rtol=1e-12
    )
    assert np.allclose(
        eng_bvh._orientations[:n], eng_brute._orientations[:n], atol=1e-12, rtol=1e-12
    )
    assert eng_bvh.get_render_data() == eng_brute.get_render_data()


# ==============================================================================
# 9. UI 2D/3D Toggle & Rendering Layer Verification (via xvfb if available)
# ==============================================================================


def test_ui_2d_3d_toggle_and_rendering():
    import shutil

    xvfb = shutil.which("xvfb-run")
    script = """
import numpy as np
from physics_sim import (
    Ball,
    CircleObstacle,
    KivyRenderer,
    LinearGravityForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
    SimulationConfig,
    Simulator,
)
from physics_sim.core import LayoutRegion, Viewport

# Standalone KivyRenderer 2D & 3D test
def no_forces(points):
    return {"vector_field": np.zeros_like(points), "overlays": []}


r = KivyRenderer(Viewport(LayoutRegion(0, 0, 640, 480), (12.0, 8.0)))
assert r.viewport.dimensions == 2
r.set_bounds((12.0, 8.0, 6.0))
assert r.viewport.dimensions == 3
r.render_frame([
    {"id": "1", "type": "BALL", "render_type": "sphere", "position": (2.0, 3.0, 4.0), "radius": 0.5, "color": (255, 0, 0), "enable_rotation": True, "orientation": (0.1, 0.2, 0.3)},
    {"id": "2", "type": "RECTANGLE_OBSTACLE", "render_type": "box", "position": (6.0, 4.0, 2.0), "width": 2.0, "height": 1.0, "depth": 1.5, "color": (100, 100, 100)},
    {"id": "3", "type": "CIRCLE_OBSTACLE", "render_type": "sphere_static", "position": (8.0, 5.0, 3.0), "radius": 0.8, "color": (80, 80, 80)},
], no_forces)
assert len(r.layers.entities.children) > 0

# Simulator 2D/3D UI toggle contract
cfg = SimulationConfig(screen_width=900, screen_height=650, sim_width=12.0, sim_height=8.0, sim_depth=6.0)
eng = NumpyPhysicsEngine(bounds=(12.0, 8.0))
sim = Simulator(cfg, eng)
sim.setup()
sim.engine.add_entity(Ball(np.array([3.0, 3.0]), np.array([1.0, 0.0])))
sim.engine.add_force(LinearGravityForce())
assert sim.engine.dimensions == 2
assert len(sim.engine.get_render_data()) == 1
assert len(sim.engine.get_forces()) == 1

# Toggle UI 2D -> 3D: removes all entities and forces, switches rendering to 3D
sim.control_section.display_controls._toggle_dimension()
assert sim.engine.dimensions == 3
assert sim.viewport_section.renderer.viewport.dimensions == 3
assert len(sim.engine.get_render_data()) == 0
assert len(sim.engine.get_forces()) == 0
assert "3D" in sim.control_section.display_controls.dimension_button.text

# Add 3D entities and step/render
sim.engine.add_entity(Ball(np.array([3.0, 3.0, 3.0]), np.array([1.0, 0.0, 0.0])))
sim.engine.add_force(LinearGravityForce())
sim.on_update(1.0 / 60.0)
assert len(sim.engine.get_render_data()) == 1

# Toggle UI 3D -> 2D: removes all entities and forces, switches rendering to 2D
sim.control_section.display_controls._toggle_dimension()
assert sim.engine.dimensions == 2
assert sim.viewport_section.renderer.viewport.dimensions == 2
assert len(sim.engine.get_render_data()) == 0
assert len(sim.engine.get_forces()) == 0
assert "2D" in sim.control_section.display_controls.dimension_button.text
"""
    from pathlib import Path
    venv_py = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = ([xvfb, "-a"] if xvfb else []) + [py_exe, "-c", script]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, f"UI test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ==============================================================================
# 10. Additional Edge Cases: Array Growth, Removal, 3D Obstacles, Post-Step Mismatch
# ==============================================================================


def test_3d_array_growth_and_entity_removal_integrity():
    eng3 = NumpyPhysicsEngine(bounds=(30.0, 30.0, 30.0))
    # Add > INITIAL_CAPACITY (16) entities of all 3 types
    for i in range(20):
        eng3.add_entity(
            Ball(
                position=np.array([2.0 + i, 5.0, 5.0]),
                velocity=np.array([0.1 * i, -0.2, 0.3]),
                radius=0.3,
                mass=1.0 + i * 0.1,
                enable_rotation=(i % 2 == 0),
                angular_velocity=np.array([0.1 * i, 0.2 * i, 0.3 * i]),
                entity_id=f"ball_{i}",
            )
        )
    for j in range(5):
        eng3.add_entity(
            RectangleObstacle(
                position=np.array([3.0 + j * 4.0, 15.0, 15.0]),
                width=1.0 + j * 0.2,
                height=1.5,
                depth=2.0 + j * 0.5,
                entity_id=f"box_{j}",
            )
        )
    for k in range(4):
        eng3.add_entity(
            CircleObstacle(
                position=np.array([4.0 + k * 4.0, 20.0, 20.0]),
                radius=0.6 + k * 0.1,
                entity_id=f"circ_{k}",
            )
        )

    assert eng3._n_entities == 29

    # Remove several middle entities to exercise swap-with-last across all arrays
    eng3.remove_entity("ball_0")
    eng3.remove_entity("box_1")
    eng3.remove_entity("ball_10")
    eng3.remove_entity("circ_0")
    eng3.remove_entity("nonexistent_id")

    assert eng3._n_entities == 25

    # Verify remaining entities preserved their exact properties
    b19 = eng3.get_entity_for_editing("ball_19")
    assert isinstance(b19, Ball)
    assert np.allclose(b19.angular_velocity, [1.9, 3.8, 5.7])

    box4 = eng3.get_entity_for_editing("box_4")
    assert isinstance(box4, RectangleObstacle)
    assert math.isclose(box4.depth, 4.0)

    eng3.step(1.0 / 60.0)
    assert len(eng3.get_render_data()) == 25


def test_post_step_force_mutation_raises_on_next_step_or_render():
    eng3 = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    f = CentralGravityForce(center=[5.0, 5.0, 5.0])
    eng3.add_force(f)
    eng3.add_entity(Ball(np.array([3.0, 3.0, 3.0]), np.zeros(3)))

    # Valid step first
    eng3.step(1.0 / 60.0)

    # Mutate force center to 2D
    f.center = np.array([5.0, 5.0])
    with pytest.raises(ValueError):
        eng3.step(1.0 / 60.0)
    with pytest.raises(ValueError):
        eng3.get_forces_render_data(np.empty((0, 3)))


def test_3d_box_all_six_faces_and_sphere_static_collisions():
    eng3 = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    # Central box at (10, 10, 10) with extents 2x2x2 => [9..11]^3
    eng3.add_entity(
        RectangleObstacle(
            position=np.array([10.0, 10.0, 10.0]),
            width=2.0,
            height=2.0,
            depth=2.0,
            friction_coefficient=0.5,
            entity_id="center_box",
        )
    )
    # Place 6 balls approaching each of the 6 faces (+X, -X, +Y, -Y, +Z, -Z)
    configs = [
        ("px", [11.4, 10.0, 10.0], [-5.0, 1.0, 0.0], 0, 1.0),
        ("nx", [8.6, 10.0, 10.0], [5.0, 1.0, 0.0], 0, -1.0),
        ("py", [10.0, 11.4, 10.0], [1.0, -5.0, 0.0], 1, 1.0),
        ("ny", [10.0, 8.6, 10.0], [1.0, 5.0, 0.0], 1, -1.0),
        ("pz", [10.0, 10.0, 11.4], [1.0, 0.0, -5.0], 2, 1.0),
        ("nz", [10.0, 10.0, 8.6], [1.0, 0.0, 5.0], 2, -1.0),
    ]
    for bid, pos, vel, _, _ in configs:
        eng3.add_entity(
            Ball(
                position=np.array(pos, dtype=np.float64),
                velocity=np.array(vel, dtype=np.float64),
                radius=0.5,
                restitution=1.0,
                enable_rotation=True,
                entity_id=bid,
            )
        )

    eng3.step(1e-4)

    for bid, _, _, axis, expected_sign in configs:
        b = eng3.get_entity_for_editing(bid)
        assert b.velocity[axis] * expected_sign > 0.0, f"Ball {bid} did not bounce off face"
        assert np.linalg.norm(b.angular_velocity) > 0.0, f"Ball {bid} did not acquire spin"

    # Static sphere collision in 3D with rotation
    eng_sph = NumpyPhysicsEngine(bounds=(20.0, 20.0, 20.0))
    eng_sph.add_entity(
        CircleObstacle(
            position=np.array([10.0, 10.0, 10.0]),
            radius=1.0,
            friction_coefficient=0.8,
            entity_id="obs_sph",
        )
    )
    eng_sph.add_entity(
        Ball(
            position=np.array([10.0, 10.0, 11.4]),
            velocity=np.array([4.0, 0.0, -6.0]),
            radius=0.5,
            restitution=0.9,
            friction_coefficient=0.8,
            enable_rotation=True,
            entity_id="dyn_sph",
        )
    )
    eng_sph.step(1e-4)
    bs = eng_sph.get_entity_for_editing("dyn_sph")
    assert bs.velocity[2] > 0.0
    assert bs.angular_velocity[1] > 0.0
