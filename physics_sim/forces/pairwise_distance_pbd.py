from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from physics_sim.core import Force
from physics_sim.core.validation import (
    SUPPORTED_DIMENSIONS,
    validate_finite_scalar,
)


class PairwiseDistancePBDForce(Force):
    """PBD constraint to keep nearby dynamic entities at a target distance."""

    def __init__(self, rest_length: float = 1.5, max_distance: float = 2.0):
        super().__init__("PairwiseDistancePBD")
        self.rest_length = validate_finite_scalar(rest_length, name="rest_length")
        self.max_distance = validate_finite_scalar(max_distance, name="max_distance")

    @classmethod
    def get_name(cls) -> str:
        return "PairwiseDistancePBD"

    @classmethod
    def get_description(cls) -> str:
        return "Keeps balls that are near each other at the same distance."

    @classmethod
    def is_unique(cls) -> bool:
        return True

    def validate_for_dimensions(self, dimensions: int) -> None:
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Unsupported dimensions: {dimensions}")

    def apply_force(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        entity_types: np.ndarray,
        dt: float,
        **kwargs,
    ) -> np.ndarray:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Invalid positions shape: {pos.shape}")
        return np.zeros_like(pos)

    def apply_constraints(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        entity_types: np.ndarray,
        dt: float,
        **kwargs,
    ) -> np.ndarray:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Invalid positions shape: {pos.shape}")
        return _relax_pairwise_distance_positions(
            positions=pos,
            rest_length=self.rest_length,
            max_distance=self.max_distance,
        )

    def get_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        return {}

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        return {
            "rest_length": {
                "type": "float",
                "default": 1.5,
                "min": 0.0,
                "max": 10.0,
                "label": "Rest length",
            },
            "max_distance": {
                "type": "float",
                "default": 2.0,
                "min": 0.0,
                "max": 10.0,
                "label": "Max distance",
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "rest_length": {
                "type": "float",
                "default": float(self.rest_length),
                "min": 0.0,
                "max": 10.0,
                "label": "Rest length",
            },
            "max_distance": {
                "type": "float",
                "default": float(self.max_distance),
                "min": 0.0,
                "max": 10.0,
                "label": "Max distance",
            },
        }

    def update_parameters(self, config: dict[str, Any]) -> bool:
        try:
            if "rest_length" in config:
                self.rest_length = validate_finite_scalar(
                    config["rest_length"], name="rest_length"
                )
            if "max_distance" in config:
                self.max_distance = validate_finite_scalar(
                    config["max_distance"], name="max_distance"
                )
            return True
        except (ValueError, TypeError):
            return False


@njit(cache=True)
def _relax_pairwise_distance_positions(
    positions: np.ndarray,
    rest_length: float,
    max_distance: float,
) -> np.ndarray:
    n = positions.shape[0]
    dim = positions.shape[1]
    updated = positions.copy()
    if n < 2:
        return updated

    for i in range(n):
        nearest_j = -1
        nearest_dist = 1e18
        for j in range(n):
            if i == j:
                continue
            dist_sq = 0.0
            for k in range(dim):
                diff = positions[i, k] - positions[j, k]
                dist_sq += diff * diff
            dist = np.sqrt(dist_sq)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_j = j

        if nearest_j < 0:
            continue

        d = nearest_dist
        if d > max_distance or d <= 1e-10:
            continue

        corr = rest_length - d
        for k in range(dim):
            dir_k = (positions[i, k] - positions[nearest_j, k]) / d
            delta_k = 0.5 * dir_k * corr
            updated[i, k] += delta_k
            updated[nearest_j, k] -= delta_k

    return updated
