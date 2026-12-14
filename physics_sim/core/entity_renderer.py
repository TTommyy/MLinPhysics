from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from .viewport import Viewport

# See ForceRenderer.tint_at
TintAt = Callable[[np.ndarray], np.ndarray | None]


class EntityRenderer(ABC):
    """Draws balls and obstacles."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Name of this way of drawing entities."""

    @abstractmethod
    def render(
        self,
        viewport: Viewport,
        entities: list[dict],
        selected_ids: set[str],
        tint_at: TintAt,
    ) -> None:
        """Draw exactly these entities, given as PhysicsEngine.get_render_data does."""

    @abstractmethod
    def clear(self) -> None:
        """Remove everything this renderer has drawn."""
