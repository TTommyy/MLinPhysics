"""Which trails the user wants to see."""

TRAILS_OFF, TRAILS_ALL, TRAILS_CHOSEN = TRAIL_MODES = ("off", "all", "chosen")


class TrailChoice:
    def __init__(self) -> None:
        self.mode: str = TRAILS_OFF
        self.chosen: set[str] = set()  # kept in the other modes

    def next_mode(self) -> None:
        self.mode = TRAIL_MODES[(TRAIL_MODES.index(self.mode) + 1) % len(TRAIL_MODES)]

    def is_on(self, ball_id: str) -> bool:
        """What the ball's Trail button shows."""
        return self.mode == TRAILS_ALL or ball_id in self.chosen

    @property
    def can_choose(self) -> bool:
        return self.mode != TRAILS_ALL

    def toggle(self, ball_id: str) -> None:
        """Turning one on while trails are off also shows it."""
        if not self.can_choose:
            return
        if ball_id in self.chosen:
            self.chosen.remove(ball_id)
            return
        self.chosen.add(ball_id)
        self.mode = TRAILS_CHOSEN

    def forget(self, ball_id: str) -> None:
        self.chosen.discard(ball_id)
