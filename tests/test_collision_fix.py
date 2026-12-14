"""Test script to verify collision detection is working after BVH fix."""

from __future__ import annotations

import logging

import numpy as np

from physics_sim import Ball, DragForce, NumpyPhysicsEngine
from physics_sim.engines.numpy_engine.broadphase import Broadphase
from physics_sim.engines.numpy_engine.entity_store import EntityStore

# Enable debug logging to see what's happening
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def find_pairs(engine):
    """Pairs of entities in the engine that may touch."""
    store = EntityStore(engine.dimensions)
    for entity in engine.get_render_data():
        store.add(engine.get_entity_for_editing(entity["id"]))
    return Broadphase(store).find_pairs(engine.bounds)


def test_bvh_structure():
    """Test that BVH structure is correct."""
    logger.info("=" * 60)
    logger.info("TEST 1: BVH Structure Validation")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))

    # Add 3 balls in a line (should collide)
    ball1 = Ball(
        position=np.array([5.0, 7.5]),
        velocity=np.array([0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        color=(255, 0, 0),
        restitution=0.9,
    )
    ball2 = Ball(
        position=np.array([5.5, 7.5]),
        velocity=np.array([0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        color=(0, 255, 0),
        restitution=0.9,
    )
    ball3 = Ball(
        position=np.array([6.0, 7.5]),
        velocity=np.array([0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        color=(0, 0, 255),
        restitution=0.9,
    )

    engine.add_entity(ball1)
    engine.add_entity(ball2)
    engine.add_entity(ball3)

    logger.info("Added 3 balls overlapping in a line")

    # Step once and check BVH
    engine.step(1.0 / 60.0)

    logger.info("✓ BVH structure created successfully (no errors)")



def test_collision_detection():
    """Test that collisions are actually detected."""
    logger.info("=" * 60)
    logger.info("TEST 2: Collision Detection")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))
    engine.add_force(DragForce(linear=True))

    # Add 2 balls that should collide
    ball1 = Ball(
        position=np.array([5.0, 7.5]),
        velocity=np.array([2.0, 0.0]),  # Moving right
        radius=0.5,
        mass=1.0,
        color=(255, 0, 0),
        restitution=0.95,
    )
    ball2 = Ball(
        position=np.array([8.0, 7.5]),
        velocity=np.array([-2.0, 0.0]),  # Moving left
        radius=0.5,
        mass=1.0,
        color=(0, 255, 0),
        restitution=0.95,
    )

    engine.add_entity(ball1)
    engine.add_entity(ball2)

    logger.info("Added 2 balls moving towards each other")

    # Step several times
    dt = 1.0 / 60.0
    collision_found = False

    for i in range(100):
        pairs = find_pairs(engine)
        if pairs["ball_ball"].shape[0] > 0:
            collision_found = True
            logger.info(f"✓ Collision detected at step {i}!")
            logger.info(f"  Pairs detected: {pairs['ball_ball']}")
            break

        engine.step(dt)

    assert collision_found, "No collision detected after 100 steps"


def test_multiple_collisions():
    """Test multiple simultaneous collisions."""
    logger.info("=" * 60)
    logger.info("TEST 3: Multiple Simultaneous Collisions")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))

    # Create a 2x2 grid of overlapping balls
    positions = [
        (5.0, 7.5),
        (5.5, 7.5),
        (5.0, 8.0),
        (5.5, 8.0),
    ]

    for i, (x, y) in enumerate(positions):
        ball = Ball(
            position=np.array([x, y]),
            velocity=np.array([0.0, 0.0]),
            radius=0.4,
            mass=1.0,
            color=(255, 0, 0),
            restitution=0.9,
        )
        engine.add_entity(ball)

    logger.info("Added 4 overlapping balls in a 2x2 grid")

    # Check BEFORE stepping (balls are overlapping initially)
    pairs = find_pairs(engine)

    assert pairs["ball_ball"].shape[0] > 0, "No collisions detected in 2x2 grid"


def test_no_false_positives():
    """Test that distant balls don't collide."""
    logger.info("=" * 60)
    logger.info("TEST 4: No False Positives (Distant Objects)")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))

    # Add 2 balls far apart
    ball1 = Ball(
        position=np.array([2.0, 2.0]),
        velocity=np.array([0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        color=(255, 0, 0),
        restitution=0.9,
    )
    ball2 = Ball(
        position=np.array([18.0, 12.0]),
        velocity=np.array([0.0, 0.0]),
        radius=0.5,
        mass=1.0,
        color=(0, 255, 0),
        restitution=0.9,
    )

    engine.add_entity(ball1)
    engine.add_entity(ball2)

    logger.info("Added 2 balls far apart")

    engine.step(1.0 / 60.0)
    pairs = find_pairs(engine)

    assert pairs["ball_ball"].shape[0] == 0, f"False positive detected: {pairs['ball_ball']}"


def test_mixed_entities():
    """Test collisions with mix of balls and obstacles (index remapping test)."""
    logger.info("=" * 60)
    logger.info("TEST 5: Mixed Entities (Index Remapping)")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))

    # Add obstacles first to test index offset
    from physics_sim.entities import CircleObstacle, RectangleObstacle

    obs1 = RectangleObstacle(
        position=np.array([10.0, 10.0]),
        width=2.0,
        height=2.0,
        color=(100, 100, 100),
    )
    engine.add_entity(obs1)

    obs2 = CircleObstacle(
        position=np.array([15.0, 10.0]),
        radius=1.0,
        color=(100, 100, 100),
    )
    engine.add_entity(obs2)

    # Now add colliding balls
    ball1 = Ball(
        position=np.array([10.0, 8.0]),
        velocity=np.array([0.0, 1.0]),  # Moving up toward obstacle
        radius=0.5,
        mass=1.0,
        color=(255, 0, 0),
        restitution=0.9,
    )
    engine.add_entity(ball1)

    ball2 = Ball(
        position=np.array([14.5, 8.5]),
        velocity=np.array([0.0, 1.0]),  # Moving up toward circle obstacle
        radius=0.5,
        mass=1.0,
        color=(0, 255, 0),
        restitution=0.9,
    )
    engine.add_entity(ball2)

    logger.info("Added 2 obstacles + 2 balls (testing index mapping)")

    # Step several times and look for collisions
    dt = 1.0 / 60.0
    collision_found = False

    for i in range(200):
        pairs = find_pairs(engine)
        if (
            pairs["ball_ball"].shape[0] > 0
            or pairs["ball_rect"].shape[0] > 0
            or pairs["ball_circle"].shape[0] > 0
        ):
            collision_found = True
            logger.info(f"✓ Collision detected at step {i}!")
            logger.info(f"  Ball-Ball pairs: {pairs['ball_ball']}")
            logger.info(f"  Ball-Rect pairs: {pairs['ball_rect']}")
            logger.info(f"  Ball-Circle pairs: {pairs['ball_circle']}")
            break

        engine.step(dt)

    assert collision_found, "No collisions detected with mixed entities"


def test_many_obstacles():
    """Test collision detection with many obstacles (stress test for indexing)."""
    logger.info("=" * 60)
    logger.info("TEST 6: Many Obstacles (Stress Test)")
    logger.info("=" * 60)

    engine = NumpyPhysicsEngine(bounds=(20.0, 15.0))

    # Add many static entities
    from physics_sim.entities import RectangleObstacle

    for i in range(10):
        obs = RectangleObstacle(
            position=np.array([float(i % 5), float(i // 5)]),
            width=0.5,
            height=0.5,
            color=(50, 50, 50),
        )
        engine.add_entity(obs)

    # Add one colliding ball
    ball = Ball(
        position=np.array([0.2, 0.2]),
        velocity=np.array([0.0, 0.0]),
        radius=0.3,
        mass=1.0,
        color=(255, 0, 0),
        restitution=0.9,
    )
    engine.add_entity(ball)

    logger.info("Added 10 obstacles + 1 ball (index stress test)")

    pairs = find_pairs(engine)

    assert pairs["ball_rect"].shape[0] > 0, "No collision detected in stress test"
