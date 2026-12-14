"""The renderer is made of separate parts that only use each other's public interface."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physics_sim.core import (
    EntityRenderer,
    ForceRenderer,
    GridRenderer,
    LayoutRegion,
    Renderer,
    Viewport,
)

PACKAGE = Path(__file__).resolve().parent.parent / "physics_sim"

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


class FakeEntities(EntityRenderer):
    @classmethod
    def get_name(cls):
        return "fake"

    def render(self, viewport, entities, selected_ids, tint_at):
        CALLS.append(("entities", entities, selected_ids, tint_at(np.zeros((2, 3)))))

    def clear(self):
        CALLS.append(("clear entities",))


class FakeRenderer(Renderer):
    def set_selecting(self, active):
        pass

    def show_selection_circle(self, x, y, radius):
        pass

    def clear_selection_circle(self):
        pass


def _renderer(forces: type[ForceRenderer] = FakeForces, region=(0, 0, 600, 400)) -> Renderer:
    CALLS.clear()
    viewport = Viewport(LayoutRegion(*region), (6.0, 4.0, 3.0))
    return FakeRenderer(viewport, FakeGrid(), forces(), FakeEntities(), clock=lambda: 7.0)


def _gravity(points):
    return {"vector_field": np.tile([0.0, 0.0, -9.81], (len(points), 1)), "overlays": []}


def test_frame_draws_grid_then_forces_then_entities():
    renderer = _renderer()
    renderer.toggle_forces()
    renderer.selected_entity_ids = {"a"}
    renderer.render_frame(["a", "b"], _gravity)
    assert CALLS[0] == ("grid", True)
    assert CALLS[1] == ("forces", pytest.approx(9.81), 7.0)
    assert CALLS[2] == ("entities", ["a", "b"], {"a"}, None)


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


def test_nothing_is_drawn_without_room():
    _renderer(region=(0, 0, 0, 400)).render_frame([], _gravity)
    assert CALLS == []


def test_clear_clears_every_part():
    _renderer().clear()
    assert CALLS == [("clear grid",), ("clear forces",), ("clear entities",)]


def test_interfaces_cannot_be_used_half_implemented():
    for interface in (GridRenderer, ForceRenderer, EntityRenderer, Renderer):
        with pytest.raises(TypeError, match="abstract"):
            interface()


def test_settings_offer_exactly_the_registered_styles():
    code = """
from physics_sim.core import EntityRenderer, ForceRenderer, GridRenderer
from physics_sim.rendering.forces import get_supported_force_renderers
from physics_sim.rendering.grids import get_supported_grids
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES
assert [g.get_name() for g in get_supported_grids()] == list(GRID_STYLES)
assert [f.get_name() for f in get_supported_force_renderers()] == list(FORCE_STYLES)
assert all(issubclass(g, GridRenderer) for g in get_supported_grids())
assert all(issubclass(f, ForceRenderer) for f in get_supported_force_renderers())
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


# ------------------------------------------------------------------ private attributes
def _is_private(name) -> bool:
    return isinstance(name, str) and name.startswith("_") and not name.startswith("__")


def _foreign_private_names(tree: ast.AST) -> list[tuple[int, str]]:
    """Private attributes used on anything but ``self`` and ``cls``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_private(node.attr):
            owner = node.value
            if not (isinstance(owner, ast.Name) and owner.id in ("self", "cls")):
                found.append((node.lineno, ast.unparse(node)))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") in (
            "getattr", "hasattr", "setattr",
        ):  # fmt: skip
            name = node.args[1]
            if isinstance(name, ast.Constant) and _is_private(name.value):
                found.append((node.lineno, ast.unparse(node)))
    return found


def _inherited_private_names(tree: ast.AST) -> list[tuple[int, str]]:
    """Private attributes that a class uses on itself but doesn't define."""
    found = []
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        own = {
            node.name if isinstance(node, ast.FunctionDef) else node.id
            for item in cls.body
            for node in ([item] if isinstance(item, ast.FunctionDef) else ast.walk(item))
            if isinstance(node, (ast.FunctionDef, ast.Name))
        }
        uses = [
            node
            for node in ast.walk(cls)
            if isinstance(node, ast.Attribute)
            and _is_private(node.attr)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
        ]
        own |= {node.attr for node in uses if isinstance(node.ctx, ast.Store)}
        found += [(node.lineno, f"{cls.name}.{node.attr}") for node in uses if node.attr not in own]
    return found


# The physics engine is built from mixins that share private state, and looks into
# forces. Its interface is a separate piece of work.
ENGINE = PACKAGE / "engines"


@pytest.mark.parametrize(
    "path",
    [p for p in sorted(PACKAGE.rglob("*.py")) if ENGINE not in p.parents],
    ids=lambda p: str(p.relative_to(PACKAGE)),
)
def test_no_private_attributes_of_other_objects(path):
    assert _foreign_private_names(ast.parse(path.read_text())) == []


@pytest.mark.parametrize(
    "path",
    sorted([*(PACKAGE / "core").rglob("*.py"), *(PACKAGE / "rendering").rglob("*.py")]),
    ids=lambda p: str(p.relative_to(PACKAGE)),
)
def test_renderer_classes_only_use_their_own_private_attributes(path):
    assert _inherited_private_names(ast.parse(path.read_text())) == []
