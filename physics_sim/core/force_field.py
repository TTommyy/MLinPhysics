from collections.abc import Callable
from typing import Any

import numpy as np

from .viewport import Viewport

# Takes points of shape (n, d) and returns {"vector_field": (n, d), "overlays": [...]},
# see PhysicsEngine.get_forces_render_data
ForceSampler = Callable[[np.ndarray], dict[str, Any]]

# Pixels between the points that decide which force counts as strong
_REFERENCE_SPACING = {2: 62.0, 3: 100.0}


def lattice(bounds: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points filling a box, about ``spacing`` apart, shape (n, d)."""
    counts = np.maximum(2, np.round(bounds / spacing)).astype(int)
    axes = [(np.arange(n) + 0.5) * size / n for n, size in zip(counts, bounds)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(bounds))


class ForceField:
    """The force on a 1 kg ball at rest, at any point, as it is right now."""

    def __init__(self, sample: ForceSampler, viewport: Viewport):
        self._sample = sample
        spacing = _REFERENCE_SPACING[viewport.dimensions] / viewport.pixels_per_unit
        data = sample(lattice(viewport.bounds, spacing))
        # Marks such as the center of a force, as given by Force.get_render_data
        self.overlays: list[dict[str, Any]] = data["overlays"]
        magnitudes = np.linalg.norm(self._clean(data["vector_field"]), axis=1)
        nonzero = magnitudes[magnitudes > 1e-9]
        # The force drawn as "strong", in newtons, or 0 without any force. A percentile,
        # because some forces grow without limit towards their center and would make
        # everything else look weak.
        self.strong = float(np.percentile(nonzero, 95)) if len(nonzero) else 0.0

    @staticmethod
    def _clean(vectors: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(vectors).all(axis=1, keepdims=True), vectors, 0.0)

    def vectors(self, points: np.ndarray) -> np.ndarray:
        return self._clean(self._sample(points)["vector_field"])

    def directions_and_strengths(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors, and strengths limited to 1. Both are 0 where there is no force."""
        vectors = self.vectors(points)
        magnitudes = np.linalg.norm(vectors, axis=1)
        directions = vectors / np.maximum(magnitudes, 1e-12)[:, None]
        return directions, np.minimum(self.strength(magnitudes), 1.0)

    def strength(self, magnitudes: np.ndarray) -> np.ndarray:
        """0 for no force, 1 for a strong one, more above that.

        The square root keeps weak forces visible.
        """
        strengths = np.sqrt(magnitudes / self.strong)
        return np.where(magnitudes > 1e-9, strengths, 0.0)
