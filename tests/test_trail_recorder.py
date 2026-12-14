"""The recorder, driven by the real engine."""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.core import TrailHistory
from physics_sim.simulation.trail_recorder import BLOCK_STEPS, TrailRecorder

DT = 1 / 60
BIG = 1 << 40


def make_ball(ball_id, dims, i=0, **kwargs):
    return Ball(
        position=np.array([1.0 + 0.7 * i, 2.0 + 0.3 * i, 3.0][:dims]),
        velocity=np.array([0.5 + 0.1 * i, -1.0, 0.25][:dims]),
        radius=0.1,
        entity_id=ball_id,
        **kwargs,
    )


def make_engine(dims, balls=3):
    engine = NumpyPhysicsEngine(bounds=(10.0,) * dims)
    for i in range(balls):
        engine.add_entity(make_ball(f"b{i}", dims, i))
    return engine


def run(engine, recorder, steps, log=None):
    for _ in range(steps):
        before = engine.get_ball_states()
        engine.step(DT)
        after = engine.get_ball_states()
        recorder.record(before, after)
        if log is not None:
            log.append((before, after))


def path(recorder, ball_id):
    """Connected pieces of one ball, as pairs of points."""
    pieces = []
    for block in recorder.blocks():
        if ball_id not in block.ids:
            continue
        points = block.positions[:, block.ids.index(ball_id)]
        pieces += [(tuple(a), tuple(b)) for a, b in zip(points[:-1], points[1:])]
    return pieces


def pieces_of(log, ball_id, first=0, last=None):
    """The pieces the engine's own positions make, as float32."""
    points = []
    for before, after in log[first:last]:
        if ball_id in after.ids:
            if not points:
                points.append(before.positions[before.ids.index(ball_id)])
            points.append(after.positions[after.ids.index(ball_id)])
    points = np.array(points, dtype=np.float32)
    return [(tuple(a), tuple(b)) for a, b in zip(points[:-1], points[1:])]


def test_is_a_trail_history():
    assert isinstance(TrailRecorder(BIG), TrailHistory)


@pytest.mark.parametrize("dims", [2, 3])
def test_positions_are_exact(dims):
    engine, recorder, log = make_engine(dims), TrailRecorder(BIG), []
    run(engine, recorder, 600, log)
    assert recorder.step == 600
    for ball_id in ("b0", "b1", "b2"):
        pieces = path(recorder, ball_id)
        assert len(pieces) == 600
        assert pieces == pieces_of(log, ball_id)
    for block in recorder.blocks():
        assert block.positions.dtype == np.float32


def test_full_block_continues_without_a_gap():
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 300)
    first, second = recorder.blocks()
    assert first.positions.shape[0] == BLOCK_STEPS + 1
    assert second.positions.shape[0] == 300 - BLOCK_STEPS + 1
    assert np.array_equal(second.positions[0], first.positions[-1])
    assert (first.first_step, second.first_step) == (0, BLOCK_STEPS)
    assert second.key > first.key


def test_added_ball_starts_its_own_trail():
    engine, recorder = make_engine(2, balls=1), TrailRecorder(BIG)
    run(engine, recorder, 100)
    engine.add_entity(make_ball("new", 2, 5))
    run(engine, recorder, 100)
    assert len(path(recorder, "b0")) == 200
    assert len(path(recorder, "new")) == 100


@pytest.mark.parametrize("dims", [2, 3])
def test_removed_ball_does_not_mix_up_others(dims):
    engine, recorder, log = make_engine(dims), TrailRecorder(BIG), []
    run(engine, recorder, 50, log)
    engine.remove_entity("b0")
    run(engine, recorder, 50, log)
    assert len(path(recorder, "b0")) == 50
    for ball_id in ("b1", "b2"):
        assert path(recorder, ball_id) == pieces_of(log, ball_id)


def test_moved_ball_leaves_a_gap():
    engine, recorder = make_engine(2, balls=1), TrailRecorder(BIG)
    run(engine, recorder, 20)
    ball = engine.get_entity_for_editing("b0")
    ball.position = np.array([8.0, 8.0])
    assert engine.update_entity_from_object(ball)
    run(engine, recorder, 20)
    longest = max(np.linalg.norm(np.subtract(b, a)) for a, b in path(recorder, "b0"))
    assert longest < 0.1
    assert len(path(recorder, "b0")) == 40
    assert len(recorder.blocks()) == 2


def test_forgotten_ball():
    engine, recorder = make_engine(2, balls=2), TrailRecorder(BIG)
    run(engine, recorder, 30)
    revision = recorder.revision
    recorder.forget("b0")
    assert recorder.revision != revision
    assert [block.ids for block in recorder.blocks()] == [["", "b1"]]
    assert path(recorder, "b0") == []
    # the ball is still in the states, so the block can't go on
    run(engine, recorder, 10)
    old, new = recorder.blocks()
    assert old.ids == ["", "b1"] and new.ids == ["b0", "b1"]
    assert len(path(recorder, "b0")) == 10
    assert len(path(recorder, "b1")) == 40


def test_forgotten_id_reused_by_a_new_ball():
    engine, recorder = make_engine(2, balls=1), TrailRecorder(BIG)
    run(engine, recorder, 30)
    engine.remove_entity("b0")
    recorder.forget("b0")
    engine.add_entity(make_ball("b0", 2, 4))
    run(engine, recorder, 10)
    assert len(path(recorder, "b0")) == 10


def test_many_single_additions_use_little_memory():
    engine, recorder = make_engine(2, balls=0), TrailRecorder(BIG)
    for i in range(50):
        engine.add_entity(make_ball(f"b{i}", 2, i % 7))
        run(engine, recorder, 1)
    blocks = recorder.blocks()
    assert len(blocks) == 50
    assert sum(block.positions.nbytes for block in blocks[:-1]) < 60_000


def test_limit_drops_the_oldest():
    engine = make_engine(2)
    block_bytes = (BLOCK_STEPS + 1) * 3 * 2 * 4
    recorder = TrailRecorder(3 * block_bytes)
    run(engine, recorder, 5 * BLOCK_STEPS)
    revision = recorder.revision
    run(engine, recorder, BLOCK_STEPS // 2)
    assert recorder.size() <= 3 * block_bytes
    assert recorder.revision == revision
    blocks = recorder.blocks()
    assert blocks[0].first_step > 0
    assert [b.key for b in blocks] == sorted(b.key for b in blocks)
    assert blocks[-1].first_step + blocks[-1].positions.shape[0] - 1 == recorder.step


def test_newest_steps_survive_the_limit():
    engine, log = make_engine(2), []
    recorder = TrailRecorder(2 * (BLOCK_STEPS + 1) * 3 * 2 * 4)
    run(engine, recorder, 1000, log)
    assert len(path(recorder, "b0")) >= BLOCK_STEPS
    assert path(recorder, "b0") == pieces_of(log, "b0", first=1000 - len(path(recorder, "b0")))


def test_limit_below_one_block_still_records():
    engine, recorder = make_engine(2), TrailRecorder(1)
    run(engine, recorder, 300)
    blocks = recorder.blocks()
    assert len(blocks) == 1
    assert blocks[0].positions.shape[0] == 300 - BLOCK_STEPS + 1
    assert recorder.step == 300


def test_clear_keeps_counting_steps():
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 20)
    revision = recorder.revision
    recorder.clear()
    assert recorder.blocks() == []
    assert recorder.revision != revision
    assert recorder.step == 20
    run(engine, recorder, 5)
    assert recorder.step == 25
    assert recorder.blocks()[0].first_step == 20
    assert len(path(recorder, "b0")) == 5


def test_no_balls_then_balls():
    engine, recorder = make_engine(2, balls=0), TrailRecorder(BIG)
    run(engine, recorder, 10)
    assert recorder.step == 10
    assert recorder.blocks() == []
    engine.add_entity(make_ball("b0", 2))
    run(engine, recorder, 10)
    assert recorder.step == 20
    block = recorder.blocks()[0]
    assert block.first_step == 10
    assert len(path(recorder, "b0")) == 10


def test_balls_then_no_balls_then_the_same_balls_do_not_join():
    engine, recorder = make_engine(2, balls=1), TrailRecorder(BIG)
    run(engine, recorder, 5)
    engine.remove_entity("b0")
    run(engine, recorder, 5)
    engine.add_entity(make_ball("b0", 2))
    run(engine, recorder, 5)
    blocks = recorder.blocks()
    assert [b.first_step for b in blocks] == [0, 10]


def test_blocks_only_have_recorded_rows():
    engine, recorder = make_engine(3), TrailRecorder(BIG)
    run(engine, recorder, 10)
    (block,) = recorder.blocks()
    assert block.positions.shape == (11, 3, 3)


def test_a_growing_block_keeps_its_key_and_first_step():
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 10)
    (early,) = recorder.blocks()
    run(engine, recorder, 10)
    (later,) = recorder.blocks()
    assert (later.key, later.first_step) == (early.key, early.first_step)
    assert later.positions.shape[0] == 21
    assert np.array_equal(later.positions[:11], early.positions)


def test_a_block_keeps_its_key_when_it_is_cut():
    engine, recorder = make_engine(2, balls=2), TrailRecorder(BIG)
    run(engine, recorder, 10)
    (growing,) = recorder.blocks()
    engine.remove_entity("b0")
    run(engine, recorder, 1)
    cut, newest = recorder.blocks()
    assert cut.key == growing.key and cut.first_step == growing.first_step
    assert newest.key > cut.key
    assert cut.positions.base is None


def test_forget_does_not_change_the_states_it_was_given():
    engine, recorder = make_engine(2, balls=2), TrailRecorder(BIG)
    before = engine.get_ball_states()
    engine.step(DT)
    recorder.record(before, engine.get_ball_states())
    recorder.forget("b0")
    assert before.ids == ["b0", "b1"]
    assert engine.get_ball_states().ids == ["b0", "b1"]
    run(engine, recorder, 3)
    assert recorder.blocks()[-1].ids == ["b0", "b1"]
