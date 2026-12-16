import time
from collections.abc import Callable
from dataclasses import replace
from functools import cache

from kivy.base import EventLoop

from physics_sim.core import Renderer, Viewport
from physics_sim.textures import EntityTextures
from physics_sim.trail_settings import TrailSettings
from physics_sim.view_styles import ViewStyles

from .background import Background
from .entities import TexturedEntities
from .forces import get_supported_force_renderers
from .grids import get_supported_grids
from .layers import Layers
from .selection_overlay import SelectionOverlay
from .shared.text import TextTextureCache
from .trails import get_supported_trails


def _styles(classes: list[type], *args) -> Callable[[str], object]:
    """Gives the part with a name. It is created when it is first needed, and then kept."""
    by_name = {cls.get_name(): cls for cls in classes}
    return cache(lambda name: by_name[name](*args))


class KivyRenderer(Renderer):
    """Draws the simulation with Kivy, in the styles from the settings."""

    def __init__(
        self,
        viewport: Viewport,
        textures: EntityTextures | None = None,
        view: ViewStyles | None = None,
        trails: TrailSettings | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        EventLoop.ensure_window()
        view = view or ViewStyles()
        self.layers = Layers()
        text = TextTextureCache()
        self._textures = textures or EntityTextures()
        self._textured = TexturedEntities(self.layers, self._textures)
        self._grid_style = _styles(get_supported_grids(), self.layers, text)
        self._force_style = _styles(get_supported_force_renderers(), self.layers, text)
        self._trail_style = _styles(
            get_supported_trails(), self.layers, trails or TrailSettings()
        )
        super().__init__(
            viewport,
            grid=self._grid_style(view.grid),
            forces=self._force_style(view.forces),
            trails=self._trail_style(view.trails),
            entities=self._textured,
            clock=clock,
        )
        self._background = Background(self.layers)
        self._selection = SelectionOverlay(self.layers)
        self._draw_surroundings()

    def _draw_surroundings(self) -> None:
        self._background.draw(self.viewport)
        self._selection.draw(self.viewport.region)

    def set_region(self, x: float, y: float, width: float, height: float) -> None:
        super().set_region(x, y, width, height)
        self._draw_surroundings()

    def set_bounds(self, bounds: tuple[float, ...]) -> None:
        super().set_bounds(bounds)
        self._draw_surroundings()

    # ------------------------------------------------------------------ styles
    def set_grid_style(self, name: str) -> None:
        self.set_grid(self._grid_style(name))

    def set_force_style(self, name: str) -> None:
        self.set_forces(self._force_style(name))

    def set_trail_style(self, name: str) -> None:
        self.set_trails(self._trail_style(name))

    def set_texture(self, kind: str, style: str) -> None:
        self._textures = replace(self._textures, **{kind: style})
        self._textured.set_textures(self._textures)

    # ------------------------------------------------------------------ selecting
    def set_selecting(self, active: bool) -> None:
        self._selection.active = bool(active)
        self._selection.draw(self.viewport.region)

    def show_selection_circle(self, x: float, y: float, radius: float) -> None:
        self._selection.circle = (float(x), float(y), float(radius))
        self._selection.draw(self.viewport.region)

    def clear_selection_circle(self) -> None:
        self._selection.circle = None
        self._selection.draw(self.viewport.region)
