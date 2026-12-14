"""The simulation speeds the user can pick."""

SPEEDS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_SPEED = 1.0


def format_speed(speed: float) -> str:
    if speed in SPEEDS:
        if speed < 1.0:
            return f"1/{round(1 / speed)}x"
        return f"{round(speed)}x"
    return f"{speed:.1f}x"
