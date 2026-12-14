"""Texture settings and the generated texture maps (no Kivy needed)."""

import logging
import subprocess
import sys

import numpy as np
import pytest

from physics_sim import SimulationConfig
from physics_sim.textures import TEXTURE_STYLES, EntityTextures, disc_map, tile_map

ENV_VARS = {
    "ball": "MLINPHYSICS_BALL_TEXTURE",
    "rotating_ball": "MLINPHYSICS_ROTATING_BALL_TEXTURE",
    "circle": "MLINPHYSICS_CIRCLE_TEXTURE",
    "rectangle": "MLINPHYSICS_RECTANGLE_TEXTURE",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV_VARS.values():
        monkeypatch.delenv(name, raising=False)


def test_available_styles():
    assert TEXTURE_STYLES == ("flat", "matte", "glossy", "glass")


def test_defaults_to_matte():
    assert EntityTextures.from_env() == EntityTextures("matte", "matte", "matte", "matte")


@pytest.mark.parametrize("field", ENV_VARS)
def test_each_variable_sets_only_its_entity_type(monkeypatch, field):
    monkeypatch.setenv(ENV_VARS[field], "glass")
    assert EntityTextures.from_env() == EntityTextures(**{field: "glass"})


def test_value_ignores_case_and_spaces(monkeypatch):
    monkeypatch.setenv(ENV_VARS["ball"], " Glossy ")
    assert EntityTextures.from_env().ball == "glossy"


def test_empty_value_means_default(monkeypatch):
    monkeypatch.setenv(ENV_VARS["ball"], "")
    assert EntityTextures.from_env().ball == "matte"


def test_unknown_value_warns_and_uses_default(monkeypatch, caplog):
    monkeypatch.setenv(ENV_VARS["circle"], "wood")
    with caplog.at_level(logging.WARNING):
        assert EntityTextures.from_env().circle == "matte"
    assert "MLINPHYSICS_CIRCLE_TEXTURE" in caplog.text
    assert "wood" in caplog.text and "glossy" in caplog.text


def test_unknown_style_in_code_is_an_error():
    with pytest.raises(ValueError, match="wood"):
        EntityTextures(ball="wood")


def test_simulation_config_reads_the_environment(monkeypatch):
    monkeypatch.setenv(ENV_VARS["rectangle"], "flat")
    assert SimulationConfig().textures.rectangle == "flat"
    assert SimulationConfig.from_screen_size(1600, 900).textures.rectangle == "flat"
    assert SimulationConfig(textures=EntityTextures(ball="glass")).textures.ball == "glass"


MAPS = {
    "ball": lambda style: disc_map(style, static=False),
    "static": lambda style: disc_map(style, static=True),
    "tile": tile_map,
}


@pytest.mark.parametrize("shape", MAPS)
def test_maps_are_valid_and_differ_between_styles(shape):
    maps = [MAPS[shape](style) for style in TEXTURE_STYLES]
    for values in maps:
        assert values.shape == maps[0].shape and values.shape[2] == 4
        assert np.isfinite(values).all() and values.min() >= 0.0 and values.max() <= 1.0
    for i, first in enumerate(maps):
        for second in maps[i + 1 :]:
            assert np.abs(first - second).max() > 0.1


def test_only_glass_is_see_through():
    for make_map in MAPS.values():
        for style in TEXTURE_STYLES:
            assert (make_map(style)[..., 3].min() < 1.0) == (style == "glass")


def test_settings_import_without_kivy():
    code = "import sys, physics_sim.textures; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
