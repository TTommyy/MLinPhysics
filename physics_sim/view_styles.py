"""Which style the grid, the force field and the trails are drawn in."""

from dataclasses import dataclass

from physics_sim.env_choice import check_choice, choice_from_env

GRID_STYLES = ("ruled", "dots", "minimal")
FORCE_STYLES = ("flow", "arrows", "heat")
TRAIL_STYLES = ("line", "dots", "fade")
VIEW_ENV_VARS = {
    "grid": "MLINPHYSICS_GRID_STYLE",
    "forces": "MLINPHYSICS_FORCES_STYLE",
    "trails": "MLINPHYSICS_TRAIL_STYLE",
}


@dataclass(frozen=True)
class ViewStyles:
    grid: str = GRID_STYLES[0]
    forces: str = FORCE_STYLES[0]
    trails: str = TRAIL_STYLES[0]

    def __post_init__(self):
        check_choice("grid style", self.grid, GRID_STYLES)
        check_choice("forces style", self.forces, FORCE_STYLES)
        check_choice("trail style", self.trails, TRAIL_STYLES)

    @classmethod
    def from_env(cls) -> "ViewStyles":
        return cls(
            grid=choice_from_env(VIEW_ENV_VARS["grid"], GRID_STYLES, GRID_STYLES[0]),
            forces=choice_from_env(VIEW_ENV_VARS["forces"], FORCE_STYLES, FORCE_STYLES[0]),
            trails=choice_from_env(VIEW_ENV_VARS["trails"], TRAIL_STYLES, TRAIL_STYLES[0]),
        )
