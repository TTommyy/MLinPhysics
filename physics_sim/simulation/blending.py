"""Draw balls between the last two physics states."""

import numpy as np

from physics_sim.core import BallStates


def blend(entities: list[dict], before: BallStates, after: BallStates, part: float) -> None:
    """Move balls in render data to between two states. Others stay as they are."""
    rows_before = {ball_id: i for i, ball_id in enumerate(before.ids)}
    rows_after = {ball_id: i for i, ball_id in enumerate(after.ids)}
    for entity in entities:
        ball_id = entity["id"]
        if "orientation" not in entity or ball_id not in rows_before or ball_id not in rows_after:
            continue
        i, j = rows_before[ball_id], rows_after[ball_id]
        position = _between(before.positions[i], after.positions[j], part)
        entity["position"] = tuple(position.tolist())
        orientation = _between(before.orientations[i], after.orientations[j], part)
        entity["orientation"] = (
            tuple(orientation.tolist()) if orientation.ndim else float(orientation)
        )


def _between(a: np.ndarray, b: np.ndarray, part: float) -> np.ndarray:
    return a * (1.0 - part) + b * part
