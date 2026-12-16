"""The recorder, driven by the real engine."""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.core import SavedTrailBlock, TrailHistory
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


# ---------------------------------------------------------------------- saving and loading
IDS = {f"b{i}": f"b{i}" for i in range(3)}


def ends(recorder):
    return [b.first_step + len(b.positions) - 1 for b in recorder.blocks()]


@pytest.mark.parametrize("dims", [2, 3])
def test_saved_and_loaded_blocks_are_the_same(dims):
    engine, source = make_engine(dims), TrailRecorder(BIG)
    run(engine, source, 300)
    engine.remove_entity("b1")
    run(engine, source, 50)
    saved = source.saved_blocks(IDS)
    assert [block.steps_ago for block in saved] == [350, 350 - BLOCK_STEPS, 50]
    assert [block.ids for block in saved] == [["b0", "b1", "b2"]] * 2 + [["b0", "b2"]]

    target = TrailRecorder(BIG)
    run(make_engine(dims), target, 40)
    target.clear()
    revision = target.revision
    target.load(saved, IDS)
    assert target.step == 40
    assert target.revision != revision
    assert ends(target) == [40 - 50 - 44, 40 - 50, 40]
    for block, original in zip(target.blocks(), source.blocks(), strict=True):
        assert block.first_step - 40 == original.first_step - 350
        assert block.ids == original.ids
        assert block.positions.dtype == np.float32
        assert np.array_equal(block.positions, original.positions)


def test_only_these_balls_are_saved():
    engine, recorder = make_engine(2, balls=1), TrailRecorder(BIG)
    run(engine, recorder, 10)
    for i in (1, 2):
        engine.add_entity(make_ball(f"b{i}", 2, i))
    run(engine, recorder, 10)
    (block,) = recorder.saved_blocks(["b2", "box", "b1"])
    (_, newest) = recorder.blocks()
    assert block.steps_ago == 10
    assert block.ids == ["b1", "b2"]
    assert np.array_equal(block.positions, newest.positions[:, 1:])
    assert recorder.saved_size(["b2", "box", "b1"]) == 11 * 2 * 2 * 4
    assert recorder.saved_blocks(["box"]) == []
    assert recorder.saved_size(["box"]) == 0


@pytest.mark.parametrize("dims", [2, 3])
def test_saved_size_is_that_of_the_saved_positions(dims):
    engine, recorder = make_engine(dims), TrailRecorder(BIG)
    assert recorder.saved_size(IDS) == 0
    run(engine, recorder, 300)
    recorder.forget("b2")
    for ids in (["b0"], ["b0", "b1"], list(IDS)):
        blocks = recorder.saved_blocks(ids)
        assert recorder.saved_size(ids) == sum(block.positions.nbytes for block in blocks) > 0
        assert all("" not in block.ids and "b2" not in block.ids for block in blocks)


def test_loading_with_other_ids():
    engine, source = make_engine(2), TrailRecorder(BIG)
    run(engine, source, 20)
    target = TrailRecorder(BIG)
    target.load(source.saved_blocks(IDS), {"b0": "b0", "b2": "renamed"})
    (block,) = target.blocks()
    assert block.ids == ["b0", "renamed"]
    assert path(target, "b0") == path(source, "b0")
    assert path(target, "renamed") == path(source, "b2")
    nothing = TrailRecorder(BIG)
    nothing.load(source.saved_blocks(IDS), {"other": "other"})
    assert nothing.blocks() == []


@pytest.mark.parametrize("dims", [2, 3])
def test_trail_goes_on_after_loading(dims):
    engine, source, log = make_engine(dims), TrailRecorder(BIG), []
    run(engine, source, 300, log)
    target = TrailRecorder(BIG)
    run(make_engine(dims), target, 40)
    target.clear()
    target.load(source.saved_blocks(IDS), IDS)
    run(engine, target, 300, log)
    for ball_id in IDS:
        assert path(target, ball_id) == pieces_of(log, ball_id)
    blocks = target.blocks()
    assert [b.first_step for b in blocks[1:]] == ends(target)[:-1]
    assert ends(target)[-1] == target.step == 340


def test_loading_ends_the_current_block():
    engine, recorder, log = make_engine(2), TrailRecorder(BIG), []
    run(engine, recorder, 10, log)
    (growing,) = recorder.blocks()
    recorder.load([], IDS)
    (cut,) = recorder.blocks()
    assert np.array_equal(cut.positions, growing.positions)
    assert recorder.size() == 11 * 3 * 2 * 4
    run(engine, recorder, 10, log)
    assert [b.first_step for b in recorder.blocks()] == [0, 10]
    assert path(recorder, "b0") == pieces_of(log, "b0")


def test_loaded_blocks_are_sorted_in_by_their_last_step():
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 300)
    positions = np.zeros((11, 1, 2), dtype=np.float32)
    # They end at 20, 290 and 260, and the recorded ones at 256 and 300
    saved = [SavedTrailBlock(ago, ["x"], positions) for ago in (290, 20, 50)]
    recorder.load(saved, {"x": "x"})
    assert ends(recorder) == [20, 256, 260, 290, 300]
    run(engine, recorder, 1)
    assert ends(recorder) == [20, 256, 260, 290, 300, 301]


def test_limit_applies_to_loaded_blocks():
    engine, source, log = make_engine(2), TrailRecorder(BIG), []
    run(engine, source, 4 * BLOCK_STEPS, log)
    block_bytes = (BLOCK_STEPS + 1) * 3 * 2 * 4
    target = TrailRecorder(2 * block_bytes)
    target.load(source.saved_blocks(IDS)[::-1], IDS)
    assert target.size() == 2 * block_bytes
    assert path(target, "b0") == pieces_of(log, "b0", first=2 * BLOCK_STEPS)


class Reader:
    """Goes on from the newest block it read, as ``ShaderTrails`` does."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.revision = None
        self.pieces = []

    def read(self):
        if self.revision != self.recorder.revision:
            self.revision = self.recorder.revision
            self.pieces = []
            self.key, self.rows = -1, 0
        blocks = self.recorder.blocks()
        for block in reversed(blocks):
            if block.key < self.key:
                break
            first = self.rows - 1 if block.key == self.key else 0
            for column, ball_id in enumerate(block.ids):
                path = block.positions[first:, column]
                for row, (a, b) in enumerate(zip(path[:-1], path[1:]), block.first_step + first):
                    self.pieces.append((row, ball_id, tuple(a), tuple(b)))
        self.key, self.rows = blocks[-1].key, len(blocks[-1].positions)
        return sorted(self.pieces)


@pytest.mark.parametrize("steps_ago", [(290, 20, 50), (290, 10, 20, 50)])
def test_readers_get_every_piece_once_after_loading(steps_ago):
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 300)
    reader = Reader(recorder)
    reader.read()
    positions = np.zeros((11, 1, 2), dtype=np.float32)
    saved = [SavedTrailBlock(ago, ["x"], positions) for ago in steps_ago]
    recorder.load(saved, {"x": "x"})
    assert len(reader.read()) == 300 * 3 + len(saved) * 10
    for steps in (1, 1, BLOCK_STEPS, 5):
        run(engine, recorder, steps)
        assert reader.read() == Reader(recorder).read()
    assert len(reader.read()) == (300 + BLOCK_STEPS + 7) * 3 + len(saved) * 10


def test_keys_are_in_order_and_not_used_again():
    engine, recorder = make_engine(2), TrailRecorder(BIG)
    run(engine, recorder, 300)
    before = [(b, b.key) for b in recorder.blocks()]
    positions = np.zeros((11, 1, 2), dtype=np.float32)
    recorder.load([SavedTrailBlock(ago, ["x"], positions) for ago in (290, 20)], {"x": "x"})
    run(engine, recorder, 1)
    keys = [b.key for b in recorder.blocks()]
    assert keys == sorted(set(keys)) and len(keys) == 5
    assert min(keys) > max(key for _, key in before)
    assert all(block.key == key for block, key in before)


def placed_pieces(recorder, ball_id):
    """Pieces of one ball with their step, counted from now."""
    return sorted(
        (block.first_step + row - recorder.step, tuple(points[row]), tuple(points[row + 1]))
        for block in recorder.blocks()
        if ball_id in block.ids
        for points in [block.positions[:, block.ids.index(ball_id)]]
        for row in range(len(points) - 1)
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize(
    "bad, parts",
    [
        # bad rows of some balls, and the parts (first row, rows) that are left of them
        ({"b1": [0]}, {"b1": [(1, 9)]}),
        ({"b1": [4]}, {"b1": [(0, 4), (5, 5)]}),
        ({"b1": [9]}, {"b1": [(0, 9)]}),
        ({"b1": [0, 5, 9]}, {"b1": [(1, 4), (6, 3)]}),
        ({"b1": [1, 3, 8]}, {"b1": [(4, 4)]}),  # single rows have no pieces
        ({"b1": list(range(10))}, {"b1": []}),
        ({"b0": [2], "b2": [7]}, {"b0": [(0, 2), (3, 7)], "b2": [(0, 7), (8, 2)]}),
        ({"b0": [0], "b1": [4], "b2": [9]}, {"b0": [(1, 9)], "b1": [(0, 4), (5, 5)], "b2": [(0, 9)]}),
    ],
)
def test_places_that_are_not_finite_are_not_saved(dims, value, bad, parts):
    positions = np.random.default_rng(3).random((10, 3, dims), dtype=np.float32)
    for ball_id, rows in bad.items():
        positions[rows, int(ball_id[1]), dims - 1] = value  # one coordinate is enough
    source = TrailRecorder(BIG)
    source.load([SavedTrailBlock(12, list(IDS), positions)], IDS)
    run(make_engine(2, balls=0), source, 5)

    saved = source.saved_blocks(IDS)
    assert all(np.isfinite(block.positions).all() for block in saved)
    whole = [ball_id for ball_id in IDS if ball_id not in bad]
    expected = [(17, whole, 10)] if whole else []
    expected += [
        (17 - first, [ball_id], rows) for ball_id in bad for first, rows in parts[ball_id]
    ]
    assert [(b.steps_ago, b.ids, len(b.positions)) for b in saved] == expected
    assert source.saved_size(IDS) >= sum(block.positions.nbytes for block in saved)

    target = TrailRecorder(BIG)
    target.load(saved, IDS)
    for ball_id in IDS:
        finite = [p for p in placed_pieces(source, ball_id) if np.isfinite(p[1:]).all()]
        assert placed_pieces(target, ball_id) == finite
        assert len(finite) == sum(rows - 1 for _, rows in parts.get(ball_id, [(0, 10)]))
