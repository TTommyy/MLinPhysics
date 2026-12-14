"""The renderer is made of separate parts that only use each other's public interface."""

import subprocess
import sys

import numpy as np
import pytest

from physics_sim.core import (
    EntityRenderer,
    ForceRenderer,
    GridRenderer,
    LayoutRegion,
    Renderer,
    ShownTrails,
    TrailHistory,
    TrailRenderer,
    Viewport,
)

CALLS: list[tuple] = []


class FakeGrid(GridRenderer):
    @classmethod
    def get_name(cls):
        return "fake"

    def render(self, viewport, visible):
        CALLS.append(("grid", visible))

    def clear(self):
        CALLS.append(("clear grid",))


class FakeForces(ForceRenderer):
    @classmethod
    def get_name(cls):
        return "fake"

    def render(self, viewport, field, time):
        CALLS.append(("forces", field.strong, time))

    def clear(self):
        CALLS.append(("clear forces",))


class TintingForces(FakeForces):
    def tint_at(self, points):
        return np.full((len(points), 4), 0.5)


class FakeTrails(TrailRenderer):
    def __init__(self, label="trails"):
        self.label = label

    @classmethod
    def get_name(cls):
        return "fake"

    def render(self, viewport, trails):
        CALLS.append((self.label, trails))

    def clear(self):
        CALLS.append((f"clear {self.label}",))


class NoHistory(TrailHistory):
    @property
    def revision(self):
        return 0

    def blocks(self):
        return []


SHOWN = ShownTrails(NoHistory(), {"a": (1, 2, 3)}, step=4.5, timestep=0.1)


class FakeEntities(EntityRenderer):
    @classmethod
    def get_name(cls):
        return "fake"

    def render(self, viewport, entities, selected_ids, tint_at):
        CALLS.append(("entities", entities, selected_ids, tint_at(np.zeros((2, 3)))))

    def clear(self):
        CALLS.append(("clear entities",))


class FakeRenderer(Renderer):
    def set_grid_style(self, name):
        pass

    def set_force_style(self, name):
        pass

    def set_trail_style(self, name):
        pass

    def set_texture(self, kind, style):
        pass

    def set_selecting(self, active):
        pass

    def show_selection_circle(self, x, y, radius):
        pass

    def clear_selection_circle(self):
        pass


def _renderer(forces: type[ForceRenderer] = FakeForces, region=(0, 0, 600, 400)) -> Renderer:
    CALLS.clear()
    viewport = Viewport(LayoutRegion(*region), (6.0, 4.0, 3.0))
    return FakeRenderer(
        viewport, FakeGrid(), forces(), FakeTrails(), FakeEntities(), clock=lambda: 7.0
    )


def _gravity(points):
    return {"vector_field": np.tile([0.0, 0.0, -9.81], (len(points), 1)), "overlays": []}


def test_frame_draws_grid_then_forces_then_trails_then_entities():
    renderer = _renderer()
    renderer.toggle_forces()
    renderer.selected_entity_ids = {"a"}
    renderer.render_frame(["a", "b"], _gravity, SHOWN)
    assert CALLS[0] == ("grid", True)
    assert CALLS[1] == ("forces", pytest.approx(9.81), 7.0)
    assert CALLS[2] == ("trails", SHOWN)
    assert CALLS[3] == ("entities", ["a", "b"], {"a"}, None)


def test_no_trails_clears_them():
    renderer = _renderer()
    renderer.render_frame([], _gravity)
    assert CALLS[2] == ("clear trails",)
    assert not any(call[0] == "trails" for call in CALLS)


def test_set_grid_and_set_forces_clear_the_old_one():
    renderer = _renderer()
    grid, forces = FakeGrid(), TintingForces()
    renderer.set_grid(grid)
    renderer.set_forces(forces)
    assert CALLS == [("clear grid",), ("clear forces",)]
    assert renderer.grid is grid and renderer.forces is forces


def test_set_trails_clears_the_old_one():
    renderer = _renderer()
    renderer.set_trails(FakeTrails("new trails"))
    assert CALLS == [("clear trails",)]
    renderer.render_frame([], _gravity, SHOWN)
    assert ("new trails", SHOWN) in CALLS
    assert not any(call[0] == "trails" for call in CALLS)


def test_entities_get_the_tint_of_the_force_style():
    renderer = _renderer(TintingForces)
    renderer.toggle_forces()
    renderer.render_frame([], _gravity)
    assert CALLS[-1][3].shape == (2, 4)


def test_hidden_parts():
    renderer = _renderer()
    renderer.toggle_grid()

    def must_not_be_called(points):
        raise AssertionError("forces are hidden")

    renderer.render_frame([], must_not_be_called)
    assert CALLS[:2] == [("grid", False), ("clear forces",)]


def test_hidden_entities_are_cleared():
    renderer = _renderer()
    renderer.toggle_entities()
    renderer.render_frame(["a"], _gravity)
    assert ("clear entities",) in CALLS
    assert not any(call[0] == "entities" for call in CALLS)


def test_needed_entities_are_drawn_anyway():
    renderer = _renderer()
    renderer.toggle_entities()
    renderer.entities_needed = True
    renderer.render_frame(["a"], _gravity)
    assert ("entities", ["a"], set(), None) in CALLS
    assert ("clear entities",) not in CALLS


def test_nothing_is_drawn_without_room():
    _renderer(region=(0, 0, 0, 400)).render_frame([], _gravity)
    assert CALLS == []


def test_clear_clears_every_part():
    _renderer().clear()
    assert CALLS == [("clear grid",), ("clear forces",), ("clear trails",), ("clear entities",)]


def test_interfaces_cannot_be_used_half_implemented():
    for interface in (GridRenderer, ForceRenderer, TrailRenderer, EntityRenderer, Renderer):
        with pytest.raises(TypeError, match="abstract"):
            interface()


def test_settings_offer_exactly_the_registered_styles():
    code = """
from physics_sim.core import ForceRenderer, GridRenderer, TrailRenderer
from physics_sim.rendering.forces import get_supported_force_renderers
from physics_sim.rendering.grids import get_supported_grids
from physics_sim.rendering.trails import get_supported_trails
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, TRAIL_STYLES
assert [g.get_name() for g in get_supported_grids()] == list(GRID_STYLES)
assert [f.get_name() for f in get_supported_force_renderers()] == list(FORCE_STYLES)
assert [t.get_name() for t in get_supported_trails()] == list(TRAIL_STYLES)
assert all(issubclass(g, GridRenderer) for g in get_supported_grids())
assert all(issubclass(f, ForceRenderer) for f in get_supported_force_renderers())
assert all(issubclass(t, TrailRenderer) for t in get_supported_trails())
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
