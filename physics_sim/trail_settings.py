"""How much of the paths of balls is recorded and drawn."""

from dataclasses import dataclass, fields

from physics_sim.env_choice import number_from_env

TRAIL_ENV_VARS = {
    "memory_mb": "MLINPHYSICS_TRAIL_MEMORY_MB",
    "max_pieces": "MLINPHYSICS_TRAIL_MAX_PIECES",
    "dot_steps": "MLINPHYSICS_TRAIL_DOT_STEPS",
    "fade_seconds": "MLINPHYSICS_TRAIL_FADE_SECONDS",
}


@dataclass(frozen=True)
class TrailSettings:
    memory_mb: int = 256  # limit of the recorder
    max_pieces: int = 500_000  # limit of what is drawn
    dot_steps: int = 6  # steps between dots
    fade_seconds: float = 4.0  # length of the fading tail, in simulated time

    def __post_init__(self):
        for field in fields(self):
            if not getattr(self, field.name) > 0:
                raise ValueError(f"{field.name} must be above 0, got {getattr(self, field.name)!r}")

    @classmethod
    def from_env(cls) -> "TrailSettings":
        defaults = cls()
        return cls(
            **{
                field: number_from_env(variable, getattr(defaults, field))
                for field, variable in TRAIL_ENV_VARS.items()
            }
        )
