"""No object uses the private attributes of another one, or of its base classes."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "physics_sim"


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


@pytest.mark.parametrize(
    "path",
    sorted(PACKAGE.rglob("*.py")),
    ids=lambda p: str(p.relative_to(PACKAGE)),
)
def test_no_private_attributes_of_other_objects(path):
    assert _foreign_private_names(ast.parse(path.read_text())) == []


@pytest.mark.parametrize(
    "path",
    [
        p
        for name in ("core", "engines", "rendering")
        for p in sorted((PACKAGE / name).rglob("*.py"))
    ],
    ids=lambda p: str(p.relative_to(PACKAGE)),
)
def test_classes_only_use_their_own_private_attributes(path):
    assert _inherited_private_names(ast.parse(path.read_text())) == []
