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


def _extra(dims: int, ball_id: str) -> Ball:
    return Ball(
        position=np.full(dims, 9.0), velocity=np.zeros(dims), radius=0.3, entity_id=ball_id
    )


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


@pytest.mark.parametrize("dims", [2, 3])
def test_earlier_states_keep_their_ids_after_changes(dims):
    engine = _engine(dims)
    first = engine.get_ball_states()
    engine.add_entity(_extra(dims, "new"))
    second = engine.get_ball_states()
    engine.remove_entity("b0")
    third = engine.get_ball_states()
    engine.clear()
    fourth = engine.get_ball_states()
    assert first.ids == ["b0", "b1", "b2"]
    assert second.ids == ["b0", "b1", "b2", "new"]
    assert sorted(third.ids) == ["b1", "b2", "new"]
    assert fourth.ids == []
    assert len(first.positions) == 3 and len(third.positions) == 3


@pytest.mark.parametrize("dims", [2, 3])
def test_a_swap_keeps_the_count_but_changes_the_ids(dims):
    engine = _engine(dims)
    before = engine.get_ball_states()
    engine.remove_entity("b1")
    engine.add_entity(_extra(dims, "other"))
    after = engine.get_ball_states()
    assert before.ids == ["b0", "b1", "b2"]
    assert sorted(after.ids) == ["b0", "b2", "other"]
    for ball_id, position in zip(after.ids, after.positions.tolist()):
        render = {d["id"]: d["position"] for d in engine.get_render_data()}
        assert position == list(render[ball_id])


@pytest.mark.parametrize("dims", [2, 3])
def test_removing_an_obstacle_moves_balls_but_not_their_positions(dims):
    engine = _engine(dims)
    before = engine.get_ball_states()
    expected = dict(zip(before.ids, before.positions.tolist()))
    engine.remove_entity("wall")
    after = engine.get_ball_states()
    assert sorted(after.ids) == ["b0", "b1", "b2"]
    assert before.ids == ["b0", "b1", "b2"]
    assert dict(zip(after.ids, after.positions.tolist())) == expected


@pytest.mark.parametrize("dims", [2, 3])
def test_unchanged_entities_share_the_ids(dims):
    engine = _engine(dims)
    first = engine.get_ball_states()
    engine.step(1 / 60)
    assert engine.get_ball_states().ids is first.ids
    engine.add_entity(_extra(dims, "new"))
    assert engine.get_ball_states().ids is not first.ids
