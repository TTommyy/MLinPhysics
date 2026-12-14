import time
from collections.abc import Callable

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


def _by_name(classes: list[type], name: str) -> type:
    return {cls.get_name(): cls for cls in classes}[name]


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
        # All of them, because the style can be switched while running
        self._trail_styles = {
            cls.get_name(): cls(self.layers, trails or TrailSettings())
            for cls in get_supported_trails()
        }
        super().__init__(
            viewport,
            grid=_by_name(get_supported_grids(), view.grid)(self.layers, text),
            forces=_by_name(get_supported_force_renderers(), view.forces)(self.layers, text),
            trails=self._trail_styles[view.trails],
            entities=TexturedEntities(self.layers, textures or EntityTextures()),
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

    def set_trail_style(self, name: str) -> None:
        self.set_trails(self._trail_styles[name])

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
