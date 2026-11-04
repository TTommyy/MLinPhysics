"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins BALL-OBSTACLE collisions (§5.6.2) in BOTH dimensions:
- 2D twins pass against the current engine TODAY (back-compat pins);
- 3D twins are red until the 3D implementation lands (§8).

Every scenario here is friction-immune by construction: the incoming velocity
is parallel (head-on) or anti-diagonal to the collision normal, so the
post-bounce velocity has no tangential component and the friction term is a
no-op even with engine friction enabled — the pure normal response is pinned.
(Verified empirically: the 2D twins reproduce the analytic values exactly
with the default friction coefficients 0.5/0.2 active.)

One dt=0.1 step each; per §5.1.3 integration runs BEFORE collision resolution,
so the ball first travels v*dt toward the obstacle, then bounces back out.

Cases:
1. Ball into CircleObstacle (static circle in 2D / sphere in 3D), head-on,
   ball e=0.8 — §5.6.2 concrete case: obstacle r=1, ball r=0.5,
   v=(0,0,−5) integrates to 0.8 from the obstacle center, bounces to
   v'=(0,0,4) and is pushed to exactly r_ball + r_obs from the center.
2. Ball into RectangleObstacle (rectangle in 2D / box in 3D), face hit,
   e=1 — §5.6.2 concrete case: w=h(=d)=2 at (5,5[,5]), v=(0,0,−2):
   v'=(0,0,2), p' exactly r_ball above the face plane.
3. Ball into the box corner along the space diagonal, e=1: v=(−1,−1[,−1])
   into the corner — perfect reflection v'=(1,1[,1]), pushed to exactly
   r_ball from the corner point.
"""

import numpy as np

from physics_sim import Ball, CircleObstacle, NumpyPhysicsEngine, RectangleObstacle

DT = 0.1
RTOL = 1e-9
ATOL = 1e-12

BALL_RADIUS = 0.5


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(entity_id: str, position, velocity, restitution: float) -> Ball:
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        radius=BALL_RADIUS,
        mass=1.0,
        restitution=restitution,
        entity_id=entity_id,
    )


def test_ball_into_circle_obstacle_head_on_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_entity(CircleObstacle(position=(2.0, 2.0), radius=1.0))
    engine.add_entity(_make_ball("b", (2.0, 3.3), (0.0, -5.0), restitution=0.8))

    engine.step(DT)

    state = _state_of(engine, "b")
    # Bounce: v' = v - (1+e)(v.n)n = (0,-5) - 1.8*(-5)*(0,1) = (0, 4).
    np.testing.assert_allclose(state["velocity"], (0.0, 4.0), rtol=RTOL, atol=ATOL)
    # Pushed to exact contact: r_ball + r_obs above the obstacle center.
    np.testing.assert_allclose(state["position"], (2.0, 3.5), rtol=RTOL, atol=ATOL)
    center = np.array([2.0, 2.0])
    distance = np.linalg.norm(np.asarray(state["position"]) - center)
    np.testing.assert_allclose(distance, BALL_RADIUS + 1.0, rtol=RTOL, atol=ATOL)


def test_ball_into_circle_obstacle_head_on_3d() -> None:
    """§5.6.2 concrete 3D case — sphere obstacle at (2,2,0.5); red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    engine.add_entity(CircleObstacle(position=(2.0, 2.0, 0.5), radius=1.0))
    engine.add_entity(_make_ball("b", (2.0, 2.0, 1.8), (0.0, 0.0, -5.0), restitution=0.8))

    engine.step(DT)

    state = _state_of(engine, "b")
    np.testing.assert_allclose(state["velocity"], (0.0, 0.0, 4.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (2.0, 2.0, 2.0), rtol=RTOL, atol=ATOL)
    center = np.array([2.0, 2.0, 0.5])
    distance = np.linalg.norm(np.asarray(state["position"]) - center)
    np.testing.assert_allclose(distance, BALL_RADIUS + 1.0, rtol=RTOL, atol=ATOL)


def test_ball_into_rectangle_face_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_entity(RectangleObstacle(position=(5.0, 5.0), width=2.0, height=2.0))
    engine.add_entity(_make_ball("b", (5.0, 6.4), (0.0, -2.0), restitution=1.0))

    engine.step(DT)

    state = _state_of(engine, "b")
    # e=1 face bounce off the y=6 face: v'=(0, 2), p' exactly r_ball above it.
    np.testing.assert_allclose(state["velocity"], (0.0, 2.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (5.0, 6.5), rtol=RTOL, atol=ATOL)


def test_ball_into_rectangle_face_3d() -> None:
    """§5.6.2 concrete 3D case — box face at z=6; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    engine.add_entity(
        RectangleObstacle(position=(5.0, 5.0, 5.0), width=2.0, height=2.0, depth=2.0)
    )
    engine.add_entity(_make_ball("b", (5.0, 5.0, 6.4), (0.0, 0.0, -2.0), restitution=1.0))

    engine.step(DT)

    state = _state_of(engine, "b")
    np.testing.assert_allclose(state["velocity"], (0.0, 0.0, 2.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (5.0, 5.0, 6.5), rtol=RTOL, atol=ATOL)


def test_ball_into_rectangle_corner_diagonal_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_entity(RectangleObstacle(position=(5.0, 5.0), width=2.0, height=2.0))
    engine.add_entity(_make_ball("b", (6.2, 6.2), (-1.0, -1.0), restitution=1.0))

    engine.step(DT)

    state = _state_of(engine, "b")
    # Integrated to (6.1, 6.1); corner (6, 6): delta (0.1, 0.1), dist 0.1*sqrt(2).
    integrated = np.array([6.1, 6.1])
    corner = np.array([6.0, 6.0])
    delta = integrated - corner
    dist = np.linalg.norm(delta)
    normal = delta / dist
    expected_p = integrated + normal * (BALL_RADIUS - dist)

    # Anti-diagonal impact on the corner: perfect reflection v'=(1, 1).
    np.testing.assert_allclose(state["velocity"], (1.0, 1.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], expected_p, rtol=RTOL, atol=ATOL)
    # Pushed to exactly r_ball from the corner point.
    distance = np.linalg.norm(np.asarray(state["position"]) - corner)
    np.testing.assert_allclose(distance, BALL_RADIUS, rtol=RTOL, atol=ATOL)


def test_ball_into_rectangle_corner_diagonal_3d() -> None:
    """3D twin — box corner along the space diagonal; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    engine.add_entity(
        RectangleObstacle(position=(5.0, 5.0, 5.0), width=2.0, height=2.0, depth=2.0)
    )
    engine.add_entity(
        _make_ball("b", (6.2, 6.2, 6.2), (-1.0, -1.0, -1.0), restitution=1.0)
    )

    engine.step(DT)

    state = _state_of(engine, "b")
    # Integrated to (6.1, 6.1, 6.1); corner (6, 6, 6): dist 0.1*sqrt(3),
    # normal (1,1,1)/sqrt(3).
    integrated = np.array([6.1, 6.1, 6.1])
    corner = np.array([6.0, 6.0, 6.0])
    delta = integrated - corner
    dist = np.linalg.norm(delta)
    normal = delta / dist
    expected_p = integrated + normal * (BALL_RADIUS - dist)

    # v = -sqrt(3)*n exactly: perfect reflection along the diagonal.
    np.testing.assert_allclose(state["velocity"], (1.0, 1.0, 1.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], expected_p, rtol=RTOL, atol=ATOL)
    distance = np.linalg.norm(np.asarray(state["position"]) - corner)
    np.testing.assert_allclose(distance, BALL_RADIUS, rtol=RTOL, atol=ATOL)
