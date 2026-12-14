"""The force field as the drawing code sees it."""

from collections.abc import Callable
from typing import Any

import numpy as np

# Returns {"vector_field": (n, d) array, "overlays": list} for points of shape (n, d)
FieldSampler = Callable[[np.ndarray], dict[str, Any]]


def lattice(bounds: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points filling a box, about ``spacing`` apart, shape (n, d)."""
    counts = np.maximum(2, np.round(bounds / spacing)).astype(int)
    axes = [(np.arange(n) + 0.5) * size / n for n, size in zip(counts, bounds)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(bounds))


class ForceField:
    """Force on a 1 kg ball at rest, at any point."""

    def __init__(self, sample: FieldSampler, reference_points: np.ndarray):
        self._sample = sample
        data = sample(reference_points)
        self.overlays: list[dict[str, Any]] = data["overlays"]
        magnitudes = np.linalg.norm(self._clean(data["vector_field"]), axis=1)
        nonzero = magnitudes[magnitudes > 1e-9]
        # The force drawn as "strong". A percentile, because some forces grow without
        # limit towards their center and would make everything else look weak.
        self.strong = float(np.percentile(nonzero, 95)) if len(nonzero) else 0.0

    @staticmethod
    def _clean(vectors: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(vectors).all(axis=1, keepdims=True), vectors, 0.0)

    def vectors(self, points: np.ndarray) -> np.ndarray:
        return self._clean(self._sample(points)["vector_field"])

    def directions_and_strengths(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors and strengths. The strength is 0 where there is no force."""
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
