import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from .entity_renderer import EntityRenderer
from .force_field import ForceField, ForceSampler
from .force_renderer import ForceRenderer
from .grid_renderer import GridRenderer
from .trail_renderer import TrailRenderer
from .trails import ShownTrails
from .viewport import Viewport


class Renderer(ABC):
    """Draws the simulation with one renderer each for grid, forces, trails and entities.

    The parts don't know each other. This class decides what each one gets, and when.
    """

    def __init__(
        self,
        viewport: Viewport,
        grid: GridRenderer,
        forces: ForceRenderer,
        trails: TrailRenderer,
        entities: EntityRenderer,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.viewport = viewport
        self.grid = grid
        self.forces = forces
        self.trails = trails
        self.entities = entities
        self.clock = clock
        self.show_grid = True
        self.show_forces = False
        self.show_entities = True
        # Set by the caller: draw the entities even when they are switched off
        self.entities_needed = False
        self.selected_entity_ids: set[str] = set()
        self._paused = False

    # ------------------------------------------------------------------ drawing
    def render_frame(
        self,
        entities: list[dict],
        sample_forces: ForceSampler,
        trails: ShownTrails | None = None,
    ) -> None:
        """Draw everything as it is now. Without ``trails``, none are shown."""
        if self.viewport.is_empty:
            return
        self.grid.render(self.viewport, self.show_grid)
        if self.show_forces:
            field = ForceField(sample_forces, self.viewport)
            self.forces.render(self.viewport, field, self.clock())
        else:
            self.forces.clear()
        if trails is None:
            self.trails.clear()
        else:
            self.trails.render(self.viewport, trails)
        # After the forces, whose tint has to be the one of this frame
        if self.show_entities or self.entities_needed:
            self.entities.render(
                self.viewport, entities, self.selected_entity_ids, self.forces.tint_at
            )
        else:
            self.entities.clear()

    def clear(self) -> None:
        self.grid.clear()
        self.forces.clear()
        self.trails.clear()
        self.entities.clear()

    def set_region(self, x: float, y: float, width: float, height: float) -> None:
        """Move or resize the drawing on screen."""
        self.viewport.set_region(x, y, width, height)

    def set_bounds(self, bounds: tuple[float, ...]) -> None:
        """Show a simulation of another size or with other dimensions."""
        self.clear()
        self.viewport.set_bounds(bounds)

    # ------------------------------------------------------------------ styles
    def set_grid(self, grid: GridRenderer) -> None:
        """Draw the grid with this renderer from now on."""
        self.grid.clear()
        self.grid = grid

    def set_forces(self, forces: ForceRenderer) -> None:
        """Draw the force field with this renderer from now on."""
        self.forces.clear()
        self.forces = forces

    def set_trails(self, trails: TrailRenderer) -> None:
        """Draw trails with this renderer from now on."""
        self.trails.clear()
        self.trails = trails

    @abstractmethod
    def set_grid_style(self, name: str) -> None:
        """Draw the grid in another style from now on."""

    @abstractmethod
    def set_force_style(self, name: str) -> None:
        """Draw the force field in another style from now on."""

    @abstractmethod
    def set_trail_style(self, name: str) -> None:
        """Draw trails in another style from now on."""

    @abstractmethod
    def set_texture(self, kind: str, style: str) -> None:
        """Draw one kind of entity, a field of ``EntityTextures``, with another texture."""

    # ------------------------------------------------------------------ switches
    def toggle_grid(self) -> None:
        self.show_grid = not self.show_grid

    def toggle_forces(self) -> None:
        self.show_forces = not self.show_forces

    def toggle_entities(self) -> None:
        self.show_entities = not self.show_entities

    def pause(self) -> None:
        self._paused = True

    def is_paused(self) -> bool:
        return self._paused

    def toggle_pause(self) -> None:
        self._paused = not self._paused

    # ------------------------------------------------------------------ selecting
    @abstractmethod
    def set_selecting(self, active: bool) -> None:
        """Show that entities can be selected now."""

    @abstractmethod
    def show_selection_circle(self, x: float, y: float, radius: float) -> None:
        """Show the circle being drawn around entities, in pixels."""

    @abstractmethod
    def clear_selection_circle(self) -> None:
        """Remove the circle."""
