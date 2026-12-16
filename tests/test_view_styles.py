"""Grid, force and trail style settings (no Kivy needed)."""

import logging
import subprocess
import sys

import pytest

from physics_sim import SimulationConfig
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, TRAIL_STYLES, ViewStyles

GRID = "MLINPHYSICS_GRID_STYLE"
FORCES = "MLINPHYSICS_FORCES_STYLE"
TRAILS = "MLINPHYSICS_TRAIL_STYLE"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(GRID, raising=False)
    monkeypatch.delenv(FORCES, raising=False)
    monkeypatch.delenv(TRAILS, raising=False)


def test_available_styles_and_defaults():
    assert GRID_STYLES == ("ruled", "dots", "minimal")
    assert FORCE_STYLES == ("flow", "arrows", "heat")
    assert TRAIL_STYLES == ("line", "dots", "fade")
    assert ViewStyles.from_env() == ViewStyles(grid="ruled", forces="flow", trails="line")


def test_each_variable_sets_its_own_style(monkeypatch):
    monkeypatch.setenv(GRID, " Dots ")
    assert ViewStyles.from_env() == ViewStyles(grid="dots", forces="flow")
    monkeypatch.setenv(FORCES, "HEAT")
    assert ViewStyles.from_env() == ViewStyles(grid="dots", forces="heat")
    monkeypatch.setenv(TRAILS, "Fade")
    assert ViewStyles.from_env() == ViewStyles(grid="dots", forces="heat", trails="fade")


@pytest.mark.parametrize("variable", [GRID, FORCES, TRAILS])
def test_unknown_value_warns_and_uses_the_default(monkeypatch, caplog, variable):
    monkeypatch.setenv(variable, "sparkles")
    with caplog.at_level(logging.WARNING):
        assert ViewStyles.from_env() == ViewStyles()
    assert variable in caplog.text and "sparkles" in caplog.text


@pytest.mark.parametrize("field", ["grid", "forces", "trails"])
def test_unknown_style_in_code_is_an_error(field):
    with pytest.raises(ValueError, match="sparkles"):
        ViewStyles(**{field: "sparkles"})


def test_simulation_config_reads_the_environment(monkeypatch):
    monkeypatch.setenv(FORCES, "arrows")
    assert SimulationConfig().view.forces == "arrows"
    assert SimulationConfig.from_screen_size(1600, 900).view.forces == "arrows"
    assert SimulationConfig(view=ViewStyles(forces="heat")).view.forces == "heat"


def test_settings_import_without_kivy():
    code = "import sys, physics_sim.view_styles; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
