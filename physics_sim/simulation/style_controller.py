"""Connects the style buttons to the renderer."""

from dataclasses import asdict

from physics_sim.textures import TEXTURE_STYLES
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, TRAIL_STYLES


def _after(name: str, names: tuple[str, ...]) -> str:
    return names[(names.index(name) + 1) % len(names)]


class StyleController:
    def __init__(self, simulator) -> None:
        self._renderer = simulator.viewport_section.renderer
        self._controls = simulator.control_section.style_controls
        self._textures = asdict(simulator.settings.textures)
        self._controls.on_style_change = self._next_style
        self._controls.on_texture_change = self._next_texture
        for part in ("grid", "forces", "trails"):
            self._show_style(part)
        for kind, style in self._textures.items():
            self._controls.set_texture(kind, style)

    def _next_style(self, part: str) -> None:
        renderer = self._renderer
        names, switch = {
            "grid": (GRID_STYLES, renderer.set_grid_style),
            "forces": (FORCE_STYLES, renderer.set_force_style),
            "trails": (TRAIL_STYLES, renderer.set_trail_style),
        }[part]
        switch(_after(getattr(renderer, part).get_name(), names))
        self._show_style(part)

    def _show_style(self, part: str) -> None:
        self._controls.set_style(part, getattr(self._renderer, part).get_name())

    def _next_texture(self, kind: str) -> None:
        style = _after(self._textures[kind], TEXTURE_STYLES)
        self._textures[kind] = style
        self._renderer.set_texture(kind, style)
        self._controls.set_texture(kind, style)
