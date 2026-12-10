"""The app's home directory."""

import subprocess
import sys
from pathlib import Path

import pytest

from physics_sim.paths import HOME_ENV_VAR, ensure_scenes_dir, home_dir, scenes_dir


def test_env_var_name():
    assert HOME_ENV_VAR == "MLINPHYSICS_HOME"


def test_default_home(monkeypatch):
    monkeypatch.delenv(HOME_ENV_VAR)
    assert home_dir() == Path.home() / "Documents" / "MLinPhysics"
    assert scenes_dir() == Path.home() / "Documents" / "MLinPhysics" / "scenes"


def test_custom_home(monkeypatch, tmp_path):
    monkeypatch.setenv(HOME_ENV_VAR, str(tmp_path))
    assert home_dir() == tmp_path
    assert scenes_dir() == tmp_path / "scenes"


def test_tilde_expanded(monkeypatch):
    monkeypatch.setenv(HOME_ENV_VAR, "~/x")
    assert home_dir() == Path.home() / "x"


def test_empty_env_means_default(monkeypatch):
    monkeypatch.setenv(HOME_ENV_VAR, "")
    assert home_dir() == Path.home() / "Documents" / "MLinPhysics"


def test_ensure_creates_parents(monkeypatch, tmp_path):
    monkeypatch.setenv(HOME_ENV_VAR, str(tmp_path / "a" / "b"))
    created = ensure_scenes_dir()
    assert created == tmp_path / "a" / "b" / "scenes"
    assert created.is_dir()
    assert ensure_scenes_dir() == created


def test_ensure_raises_when_home_is_a_file(monkeypatch, tmp_path):
    target = tmp_path / "file"
    target.write_text("x")
    monkeypatch.setenv(HOME_ENV_VAR, str(target))
    with pytest.raises(OSError):
        ensure_scenes_dir()


def test_paths_import_without_kivy():
    code = "import sys, physics_sim.paths; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
