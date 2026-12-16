"""Decides how many physics steps a drawn frame runs."""

import time
from typing import Callable

from physics_sim.speeds import DEFAULT_SPEED, SPEEDS

MAX_FRAME_SECONDS = 0.1
MAX_STEP_SECONDS = 0.012


class SimClock:
    def __init__(self, timestep: float, timer: Callable[[], float] = time.perf_counter):
        self._timestep = timestep
        self._timer = timer
        self._speed = DEFAULT_SPEED
        self._part = 0.0
        self._due = 0.0
        self._ran = 0

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        if value not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}, got {value}")
        self._speed = value

    @property
    def part(self) -> float:
        """How far between the last two states to draw, 0 to 1."""
        return self._part

    def run(self, seconds: float, step: Callable[[], None]) -> None:
        frame = min(seconds, MAX_FRAME_SECONDS)
        total = self._part + frame * self._speed / self._timestep
        due = int(total + 1e-9)
        self._part = max(total - due, 0.0)
        self._due += due + (seconds - frame) * self._speed / self._timestep

        started = self._timer()
        for _ in range(due):
            step()
            self._ran += 1
            if self._timer() - started >= MAX_STEP_SECONDS:
                break

    def show_exact(self) -> None:
        """Draw the newest state as it is; the next step is due at once."""
        self._part = 1.0

    def take_kept_up(self) -> float:
        """Share of the due steps that ran since the last call, 1.0 if none were due."""
        kept_up = min(self._ran / self._due, 1.0) if self._due > 0 else 1.0
        self._due = 0.0
        self._ran = 0
        return kept_up
