"""Records the position of every ball after every step."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from physics_sim.core import BallStates, SavedTrailBlock, TrailBlock, TrailHistory

BLOCK_STEPS = 256


class TrailRecorder(TrailHistory):
    """Stores positions as float32 in blocks of up to ``BLOCK_STEPS`` steps.

    A block is for a fixed list of balls and its first row is the state before its first
    step. The oldest blocks are dropped when more than ``memory_limit`` bytes are held.
    """

    def __init__(self, memory_limit: int):
        self._memory_limit = memory_limit
        self._finished: list[TrailBlock] = []
        self._current: TrailBlock | None = None  # positions has BLOCK_STEPS + 1 rows
        self._rows = 0  # used rows of the current block
        self._source_ids: list[str] | None = None  # the list the current block was made from
        self._forgotten = False  # whether forget() changed the ids of the current block
        self._step = 0
        self._revision = 0
        self._next_key = 0

    @property
    def step(self) -> int:
        return self._step

    @property
    def revision(self) -> int:
        return self._revision

    def blocks(self) -> list[TrailBlock]:
        if self._current is None:
            return list(self._finished)
        return [*self._finished, self._used_part(self._current)]

    def record(self, before: BallStates, after: BallStates) -> None:
        if not before.ids:
            self._end_block()
        else:
            start = before.positions.astype(np.float32)
            if not self._continues(before.ids, start):
                self._start_block(before.ids, start)
            assert self._current is not None
            self._current.positions[self._rows] = after.positions
            self._rows += 1
        self._step += 1

    def forget(self, ball_id: str) -> None:
        for block in (*self._finished, *([self._current] if self._current else [])):
            block.ids[:] = ["" if i == ball_id else i for i in block.ids]
        self._forgotten = True
        self._revision += 1

    def clear(self) -> None:
        self._finished.clear()
        self._current = None
        self._revision += 1

    def size(self) -> int:
        held = sum(block.positions.nbytes for block in self._finished)
        return held + (self._current.positions.nbytes if self._current else 0)

    # ------------------------------------------------------------------ scene files
    def saved_blocks(self, ids: Iterable[str]) -> list[SavedTrailBlock]:
        """What was recorded of these balls, without blocks that have none of them.

        Places that aren't finite are left out, which splits the trails of their balls.
        """
        wanted = set(ids)
        saved = []
        for block in self.blocks():
            columns = [i for i, ball_id in enumerate(block.ids) if ball_id in wanted]
            if columns:
                whole = SavedTrailBlock(
                    self._step - block.first_step,
                    [block.ids[i] for i in columns],
                    block.positions[:, columns],
                )
                saved += [whole] if np.isfinite(whole.positions).all() else _finite_parts(whole)
        return saved

    def saved_size(self, ids: Iterable[str]) -> int:
        """Bytes of the positions in ``saved_blocks``, or more if some aren't finite."""
        wanted = set(ids)
        return sum(
            block.positions[:, 0].nbytes * sum(ball_id in wanted for ball_id in block.ids)
            for block in self.blocks()
        )

    def load(self, blocks: list[SavedTrailBlock], ids: dict[str, str]) -> None:
        """Add blocks that end now.

        ``ids`` maps saved ids to current ones, and others are left out.
        """
        self._end_block()
        for saved in blocks:
            columns = [i for i, ball_id in enumerate(saved.ids) if ball_id in ids]
            if columns:
                self._finished.append(
                    TrailBlock(
                        0,  # set below
                        self._step - saved.steps_ago,
                        [ids[saved.ids[i]] for i in columns],
                        saved.positions[:, columns],
                    )
                )
        self._finished.sort(key=lambda block: block.first_step + len(block.positions))
        # Renderers go on after the key of the last block, so keys must follow the new order
        self._finished = [replace(block, key=self._take_key()) for block in self._finished]
        self._drop_oldest()
        self._revision += 1

    # ------------------------------------------------------------------ blocks
    def _continues(self, ids: list[str], start: np.ndarray) -> bool:
        block = self._current
        return (
            block is not None
            and self._rows <= BLOCK_STEPS
            and ((ids is self._source_ids and not self._forgotten) or block.ids == ids)
            and np.array_equal(block.positions[self._rows - 1], start)
        )

    def _start_block(self, ids: list[str], start: np.ndarray) -> None:
        self._end_block()
        positions = np.empty((BLOCK_STEPS + 1, *start.shape), dtype=np.float32)
        positions[0] = start
        self._current = TrailBlock(self._take_key(), self._step, list(ids), positions)
        self._rows = 1
        self._source_ids = ids
        self._forgotten = False
        self._drop_oldest()

    def _take_key(self) -> int:
        self._next_key += 1
        return self._next_key - 1

    def _end_block(self) -> None:
        if self._current is None:
            return
        self._finished.append(self._used_part(self._current, copy=True))
        self._current = None

    def _used_part(self, block: TrailBlock, copy: bool = False) -> TrailBlock:
        positions = block.positions[: self._rows]
        copy = copy and self._rows < len(block.positions)
        return TrailBlock(
            block.key, block.first_step, block.ids, positions.copy() if copy else positions
        )

    def _drop_oldest(self) -> None:
        while self._finished and self.size() > self._memory_limit:
            del self._finished[0]


def _finite_parts(block: SavedTrailBlock) -> list[SavedTrailBlock]:
    """One block of the balls that are always finite, and one per finite part of each other."""
    finite = np.isfinite(block.positions).all(axis=2)
    always = finite.all(axis=0)
    parts = []
    if always.any():
        ids = [ball_id for ball_id, kept in zip(block.ids, always) if kept]
        parts.append(SavedTrailBlock(block.steps_ago, ids, block.positions[:, always]))
    for column in np.flatnonzero(~always):
        # Where finite rows start and end
        edges = np.flatnonzero(np.diff(finite[:, column], prepend=False, append=False))
        for first, end in edges.reshape(-1, 2).tolist():
            if end - first >= 2:
                parts.append(
                    SavedTrailBlock(
                        block.steps_ago - first,
                        [block.ids[column]],
                        block.positions[first:end, [column]],
                    )
                )
    return parts
