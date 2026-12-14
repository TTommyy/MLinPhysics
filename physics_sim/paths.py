"""App settings from the environment: where files live, and who saves them."""

import os
from pathlib import Path

HOME_ENV_VAR = "MLINPHYSICS_HOME"
DEFAULT_HOME = "~/Documents/MLinPhysics"
AUTHOR_ENV_VAR = "MLINPHYSICS_AUTHOR"
DEFAULT_AUTHOR = "author@mlinphysics.com"


def home_dir() -> Path:
    return Path(os.environ.get(HOME_ENV_VAR) or DEFAULT_HOME).expanduser()


def scenes_dir() -> Path:
    return home_dir() / "scenes"


def ensure_scenes_dir() -> Path:
    """Create the scenes folder if needed. Raises ``OSError`` if it can't be."""
    path = scenes_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_author() -> str:
    return os.environ.get(AUTHOR_ENV_VAR) or DEFAULT_AUTHOR
