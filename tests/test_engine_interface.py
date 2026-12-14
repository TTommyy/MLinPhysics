"""The app only needs what ``PhysicsEngine`` and ``Force`` promise."""

import ast
from pathlib import Path

import numpy as np
import pytest

from physics_sim import (
    DragForce,
    Force,
    LinearGravityForce,
    NumpyPhysicsEngine,
    PhysicsEngine,
)
from physics_sim.core import ImportReport, SceneData

PACKAGE = Path(__file__).resolve().parent.parent / "physics_sim"
BOUNDS = {2: (10.0, 8.0), 3: (10.0, 8.0, 6.0)}


class RecordingForce(Force):
    def __init__(self):
        super().__init__("Recording")
        self.told = []

    @classmethod
    def get_name(cls):
        return "Recording"

    def set_dimensions(self, dimensions):
        self.told.append(dimensions)


def _public_members(cls: type) -> set[str]:
    return {name for name in dir(cls) if not name.startswith("_")}


def test_numpy_engine_adds_nothing_to_the_interface():
    assert _public_members(NumpyPhysicsEngine) == _public_members(PhysicsEngine)


def _engine_members_used(path: Path) -> set[str]:
    """Names used as ``engine.name``, ``self.engine.name`` and so on."""
    used = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Attribute):
            owner = getattr(node.value, "attr", getattr(node.value, "id", ""))
            if owner in ("engine", "new_engine"):
                used.add(node.attr)
    return used


def test_app_only_uses_the_interface():
    used = set().union(*map(_engine_members_used, (PACKAGE / "simulation").glob("*.py")))
    assert "step" in used
    assert used <= _public_members(PhysicsEngine) | set(vars(NumpyPhysicsEngine(BOUNDS[2])))


def _imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
    return modules


@pytest.mark.parametrize(
    "package, forbidden",
    [
        ("core", ("engines", "entities", "forces", "rendering", "scene", "simulation", "ui")),
        ("engines", ("rendering", "simulation", "ui")),
        ("simulation", ("engines",)),
    ],
)
def test_packages_only_depend_on_what_is_below_them(package, forbidden):
    wrong = [
        (path.name, module)
        for path in (PACKAGE / package).rglob("*.py")
        for module in _imported_modules(path)
        if module.startswith(tuple(f"physics_sim.{name}" for name in forbidden))
    ]
    assert wrong == []


# ------------------------------------------------------------------ forces
@pytest.mark.parametrize("dims", (2, 3))
def test_engine_tells_forces_its_dimensions(dims):
    engine = NumpyPhysicsEngine(BOUNDS[dims])
    added, replacement = RecordingForce(), RecordingForce()
    engine.add_force(added)
    engine.replace_force(added, replacement)
    assert (added.told, replacement.told) == ([dims], [dims])


def test_replace_force_keeps_the_place():
    engine = NumpyPhysicsEngine(BOUNDS[2])
    forces = [LinearGravityForce(), DragForce(), RecordingForce()]
    for force in forces:
        engine.add_force(force)
    new = DragForce()
    engine.replace_force(forces[1], new)
    assert engine.get_forces() == [forces[0], new, forces[2]]


def test_replace_force_needs_an_active_force():
    engine = NumpyPhysicsEngine(BOUNDS[2])
    new = RecordingForce()
    with pytest.raises(ValueError, match="isn't active"):
        engine.replace_force(DragForce(), new)
    assert engine.get_forces() == [] and new.told == []


def test_default_gravity_follows_the_dimensions():
    gravity = LinearGravityForce()
    gravity.set_dimensions(3)
    assert gravity.acceleration.tolist() == [0.0, 0.0, -9.81]
    gravity.set_dimensions(2)
    assert gravity.acceleration.tolist() == [0.0, -9.81]


def test_chosen_gravity_is_not_changed_by_the_dimensions():
    gravity = LinearGravityForce([1.0, -2.0])
    gravity.set_dimensions(3)
    assert gravity.acceleration.tolist() == [1.0, -2.0]


# ------------------------------------------------------------------ engine
def test_create_empty_makes_the_same_kind_of_engine():
    class OtherEngine(NumpyPhysicsEngine):
        pass

    engine = OtherEngine(BOUNDS[2])
    engine.add_force(DragForce())
    engine.pause()
    new = engine.create_empty(BOUNDS[3], friction_enabled=False)
    assert type(new) is OtherEngine
    assert (new.bounds, new.dimensions, new.friction_enabled) == (BOUNDS[3], 3, False)
    assert new.get_forces() == [] and new.get_render_data() == [] and not new.is_paused()
    assert engine.dimensions == 2 and len(engine.get_forces()) == 1


def test_toggle_pause():
    engine = NumpyPhysicsEngine(BOUNDS[2])
    engine.toggle_pause()
    assert engine.is_paused()
    engine.toggle_pause()
    assert not engine.is_paused()


def test_scenes_go_through_the_types_in_core():
    engine = NumpyPhysicsEngine(BOUNDS[2])
    scene = engine.export_scene()
    assert isinstance(scene, SceneData)
    assert isinstance(engine.import_scene(scene, "replace"), ImportReport)
    assert np.allclose(scene.bounds, BOUNDS[2])
