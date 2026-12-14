import logging
import os
from collections.abc import Sequence

logger = logging.getLogger(__name__)


def choice_from_env(variable: str, options: Sequence[str], default: str) -> str:
    """Read one of ``options`` from the environment. Unknown values are logged."""
    value = os.environ.get(variable, "").strip().lower()
    if value in options:
        return value
    if value:
        logger.warning(
            "%s=%r isn't available, using %s. Available: %s",
            variable, value, default, ", ".join(options),
        )  # fmt: skip
    return default


def check_choice(name: str, value: str, options: Sequence[str]) -> None:
    if value not in options:
        raise ValueError(f"Unknown {name} {value!r}, expected one of: {', '.join(options)}")
