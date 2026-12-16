"""env.example must list every environment variable the app reads."""

import re
from pathlib import Path

from physics_sim.paths import AUTHOR_ENV_VAR, DEFAULT_AUTHOR, DEFAULT_HOME, HOME_ENV_VAR
from physics_sim.textures import TEXTURE_ENV_VARS, EntityTextures
from physics_sim.trail_settings import TRAIL_ENV_VARS, TrailSettings
from physics_sim.view_styles import VIEW_ENV_VARS, ViewStyles

ROOT = Path(__file__).resolve().parent.parent


def _example() -> dict[str, str]:
    lines = (ROOT / "env.example").read_text().splitlines()
    settings = [line for line in lines if line.strip() and not line.startswith("#")]
    return dict(line.split("=", 1) for line in settings)


def test_lists_exactly_the_variables_in_the_code():
    sources = [*(ROOT / "physics_sim").rglob("*.py"), ROOT / "main.py", ROOT / "dev.py"]
    used = set()
    for source in sources:
        used.update(re.findall(r"\bMLINPHYSICS_[A-Z0-9_]+", source.read_text()))
    assert set(_example()) == used


def test_shows_the_defaults():
    defaults = {HOME_ENV_VAR: DEFAULT_HOME, AUTHOR_ENV_VAR: DEFAULT_AUTHOR}
    for field, variable in TEXTURE_ENV_VARS.items():
        defaults[variable] = getattr(EntityTextures(), field)
    for field, variable in VIEW_ENV_VARS.items():
        defaults[variable] = getattr(ViewStyles(), field)
    for field, variable in TRAIL_ENV_VARS.items():
        defaults[variable] = str(getattr(TrailSettings(), field))
    assert _example() == defaults
