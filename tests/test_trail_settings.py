"""Trail number settings (no Kivy needed)."""

import logging
import subprocess
import sys

import pytest

from physics_sim import SimulationConfig
from physics_sim.env_choice import number_from_env
from physics_sim.trail_settings import TRAIL_ENV_VARS, TrailSettings

VARIABLES = {
    "memory_mb": ("MLINPHYSICS_TRAIL_MEMORY_MB", "64", 64),
    "max_pieces": ("MLINPHYSICS_TRAIL_MAX_PIECES", "1000", 1000),
    "dot_steps": ("MLINPHYSICS_TRAIL_DOT_STEPS", "3", 3),
    "fade_seconds": ("MLINPHYSICS_TRAIL_FADE_SECONDS", "1.5", 1.5),
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for variable in TRAIL_ENV_VARS.values():
        monkeypatch.delenv(variable, raising=False)


def test_settings_defaults_and_each_variable(monkeypatch):
    assert TrailSettings.from_env() == TrailSettings(256, 500_000, 6, 4.0)
    assert {f: v[0] for f, v in VARIABLES.items()} == TRAIL_ENV_VARS
    for field, (variable, text, value) in VARIABLES.items():
        monkeypatch.setenv(variable, text)
        settings = TrailSettings.from_env()
        assert getattr(settings, field) == value
        others = {f: getattr(TrailSettings(), f) for f in VARIABLES if f != field}
        assert {f: getattr(settings, f) for f in others} == others
        monkeypatch.delenv(variable)


@pytest.mark.parametrize("field", list(VARIABLES))
@pytest.mark.parametrize("text", ["many", "0", "-5", "nan", "inf"])
def test_wrong_numbers_warn_and_use_the_default(monkeypatch, caplog, field, text):
    variable = VARIABLES[field][0]
    monkeypatch.setenv(variable, text)
    with caplog.at_level(logging.WARNING):
        assert TrailSettings.from_env() == TrailSettings()
    assert variable in caplog.text and text in caplog.text


@pytest.mark.parametrize("field", ["memory_mb", "max_pieces", "dot_steps"])
def test_fraction_for_a_whole_number_warns(monkeypatch, caplog, field):
    variable = VARIABLES[field][0]
    monkeypatch.setenv(variable, "2.5")
    with caplog.at_level(logging.WARNING):
        assert TrailSettings.from_env() == TrailSettings()
    assert variable in caplog.text


def test_number_from_env_keeps_the_type_of_the_default(monkeypatch):
    monkeypatch.setenv("X_TEST", "7")
    assert isinstance(number_from_env("X_TEST", 3), int)
    assert isinstance(number_from_env("X_TEST", 3.0), float)
    assert number_from_env("X_UNSET", 3) == 3


@pytest.mark.parametrize("field", list(VARIABLES))
@pytest.mark.parametrize("value", [0, -1])
def test_settings_in_code_must_be_positive(field, value):
    with pytest.raises(ValueError, match=field):
        TrailSettings(**{field: value})


def test_simulation_config_reads_the_environment(monkeypatch):
    monkeypatch.setenv("MLINPHYSICS_TRAIL_DOT_STEPS", "9")
    assert SimulationConfig().trails.dot_steps == 9
    assert SimulationConfig(trails=TrailSettings(dot_steps=2)).trails.dot_steps == 2


def test_settings_without_kivy():
    code = "import sys, physics_sim.trail_settings; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
