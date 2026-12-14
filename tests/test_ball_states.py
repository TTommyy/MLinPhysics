import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine, RectangleObstacle


def _engine(dims: int, balls: int = 3) -> NumpyPhysicsEngine:
    engine = NumpyPhysicsEngine(bounds=(10.0,) * dims)
    for i in range(balls):
        engine.add_entity(
            Ball(
                position=np.array([1.0 + 2 * i, 2.0 + i, 3.0][:dims]),
                velocity=np.array([0.5, -1.0, 0.25][:dims]),
                radius=0.3,
                entity_id=f"b{i}",
            )
        )
        if i == 0:
            engine.add_entity(
                RectangleObstacle(position=(5.0,) * dims, width=1.0, height=1.0, entity_id="wall")
                if dims == 2
                else RectangleObstacle(
                    position=(5.0,) * dims, width=1.0, height=1.0, depth=1.0, entity_id="wall"
                )
            )
    return engine


@pytest.mark.parametrize("dims", [2, 3])
def test_states_match_the_render_data(dims):
    engine = _engine(dims)
    engine.step(1 / 60)
    states = engine.get_ball_states()
    balls = [d for d in engine.get_render_data() if d["type"] == "BALL"]
    assert states.ids == [d["id"] for d in balls] == ["b0", "b1", "b2"]
    assert np.array_equal(states.positions, [d["position"] for d in balls])
    assert np.array_equal(states.orientations, [d["orientation"] for d in balls])
    assert states.positions.shape == (3, dims)


@pytest.mark.parametrize("dims", [2, 3])
def test_states_are_copies(dims):
    engine = _engine(dims)
    states = engine.get_ball_states()
    positions, orientations = states.positions.copy(), states.orientations.copy()
    engine.step(1 / 60)
    assert np.array_equal(states.positions, positions)
    assert np.array_equal(states.orientations, orientations)


@pytest.mark.parametrize("dims", [2, 3])
def test_rows_follow_their_ball_after_a_removal(dims):
    engine = _engine(dims)
    first = engine.get_ball_states()
    before = dict(zip(first.ids, first.positions.tolist()))
    engine.remove_entity("b0")
    states = engine.get_ball_states()
    assert sorted(states.ids) == ["b1", "b2"]
    for ball_id, position in zip(states.ids, states.positions.tolist()):
        assert position == before[ball_id]


@pytest.mark.parametrize("dims", [2, 3])
def test_no_balls(dims):
    engine = _engine(dims, balls=0)
    engine.add_entity(
        RectangleObstacle(position=(5.0,) * dims, width=1.0, height=1.0, entity_id="wall")
        if dims == 2
        else RectangleObstacle(
            position=(5.0,) * dims, width=1.0, height=1.0, depth=1.0, entity_id="wall"
        )
    )
    states = engine.get_ball_states()
    assert states.ids == []
    assert states.positions.shape == (0, dims)
