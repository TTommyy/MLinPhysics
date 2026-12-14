from dataclasses import dataclass, field

from physics_sim.textures import EntityTextures
from physics_sim.trail_settings import TrailSettings
from physics_sim.view_styles import ViewStyles


@dataclass
class SimulationConfig:
    """Configuration for physics simulation."""

    # Display settings
    screen_width: int = 1200
    screen_height: int = 800
    window_title: str = "Simulator"
    textures: EntityTextures = field(default_factory=EntityTextures.from_env)
    view: ViewStyles = field(default_factory=ViewStyles.from_env)
    trails: TrailSettings = field(default_factory=TrailSettings.from_env)

    # Layout percentages
    control_panel_width_pct: float = 0.20
    inventory_panel_width_pct: float = 0.20
    viewport_height_pct: float = 0.40

    # Physics settings
    sim_width: float = 12
    sim_height: float = 8
    sim_depth: float = 8
    timestep: float = 1.0 / 60.0
    wall_friction: bool = True

    # Debug settings
    show_debug_info: bool = True
    energy_calc_interval: float = 0.2
    inventory_update_interval: float = 2.0

    def create_layout_manager(self):
        from physics_sim.ui.layout import LayoutManager

        return LayoutManager(
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            control_panel_width_pct=self.control_panel_width_pct,
            inventory_panel_width_pct=self.inventory_panel_width_pct,
            viewport_height_pct=self.viewport_height_pct,
        )

    @classmethod
    def from_screen_size(cls, width: int, height: int) -> "SimulationConfig":
        control_panel_width_pct = 0.15
        inventory_panel_width_pct = 0.15
        viewport_height_pct = 0.56

        control_width = int(width * control_panel_width_pct)
        inventory_width = int(width * inventory_panel_width_pct)
        viewport_width = width - control_width - inventory_width
        viewport_height = int(height * viewport_height_pct)

        sim_min_width = 20
        viewport_aspect_ratio = viewport_width / viewport_height
        sim_width = sim_min_width
        sim_height = sim_min_width / viewport_aspect_ratio

        return cls(
            screen_width=width,
            screen_height=height,
            sim_width=sim_width,
            sim_height=sim_height,
            sim_depth=sim_height,
            control_panel_width_pct=control_panel_width_pct,
            inventory_panel_width_pct=inventory_panel_width_pct,
            viewport_height_pct=viewport_height_pct,
        )
