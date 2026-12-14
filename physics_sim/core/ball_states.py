"""Where the balls are, for drawing between steps and for recording trails."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BallStates:
    """Where all balls are at one moment. Row i of the arrays is the ball ``ids[i]``.

    ``ids`` can be shared with other states of the same balls. Nobody may change it.
    """

    ids: list[str]
    positions: np.ndarray  # (n, d)
    orientations: np.ndarray  # (n,) in 2D, (n, 3) in 3D
