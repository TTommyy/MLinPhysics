from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit

from physics_sim.core import Force
from physics_sim.core.validation import (
    SUPPORTED_DIMENSIONS,
    validate_finite_scalar,
    validate_vector,
)


class SpringTetherPBDForce(Force):
    def __init__(
        self,
        center: np.ndarray | Sequence[float] = (10.0, 5.0),
        spring_k: float = 5.0,
        rest_length: float = 2.0,
    ) -> None:
        super().__init__("SpringTetherPBD")
        self.center = validate_vector(
            center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        self.k = validate_finite_scalar(spring_k, name="spring_k")
        self.rest_length = validate_finite_scalar(rest_length, name="rest_length")

    @classmethod
    def get_name(cls) -> str:
        return "SpringTetherPBD"

    @classmethod
    def get_description(cls) -> str:
        return "Ties every ball to a point with a spring."

    @classmethod
    def is_unique(cls) -> bool:
        return True

    def validate_for_dimensions(self, dimensions: int) -> None:
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        validate_vector(self.center, expected_dims=(dimensions,), name="center")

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
        center = validate_vector(
            self.center, expected_dims=(pos.shape[1],), name="center"
        )
        if pos.shape[0] == 0:
            return np.zeros_like(pos)
        return _compute_spring_tether_force(
            positions=pos,
            center=center,
            stiffness=self.k,
        )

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
        center = validate_vector(
            self.center, expected_dims=(pos.shape[1],), name="center"
        )
        if pos.shape[0] == 0:
            return pos.copy()
        return _apply_spring_tether_constraints(
            positions=pos,
            center=center,
            rest_length=self.rest_length,
        )

    def get_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        c = validate_vector(
            self.center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        if (
            sample_points is not None
            and isinstance(sample_points, np.ndarray)
            and sample_points.ndim == 2
            and sample_points.shape[1] in SUPPORTED_DIMENSIONS
        ):
            self.validate_for_dimensions(sample_points.shape[1])
        overlays = [
            {
                "kind": "dashed_circle",
                "position": c.tolist(),
                "radius": float(self.rest_length),
                "color": (80, 80, 80),
            }
        ]
        return {"overlays": overlays}

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        center_default = [10.0, 5.0, 5.0] if dimensions == 3 else [10.0, 5.0]
        label = "Center [x, y, z]" if dimensions == 3 else "Center [x, y]"
        return {
            "center": {
                "type": "vector",
                "default": center_default,
                "label": label,
            },
            "spring_k": {
                "type": "float",
                "default": 5.0,
                "min": 0.0,
                "max": 100.0,
                "label": "Spring k",
            },
            "rest_length": {
                "type": "float",
                "default": 2.0,
                "min": 0.0,
                "max": 10.0,
                "label": "Rest length",
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        c = np.asarray(self.center)
        label = "Center [x, y, z]" if c.size == 3 else "Center [x, y]"
        return {
            "center": {
                "type": "vector",
                "default": c.tolist(),
                "label": label,
            },
            "spring_k": {
                "type": "float",
                "default": float(self.k),
                "min": 0.0,
                "max": 100.0,
                "label": "Spring k",
            },
            "rest_length": {
                "type": "float",
                "default": float(self.rest_length),
                "min": 0.0,
                "max": 10.0,
                "label": "Rest length",
            },
        }

    def update_parameters(self, config: dict[str, Any]) -> bool:
        try:
            if "center" in config:
                self.center = validate_vector(
                    config["center"],
                    expected_dims=SUPPORTED_DIMENSIONS,
                    name="center",
                )
            if "spring_k" in config:
                self.k = validate_finite_scalar(config["spring_k"], name="spring_k")
            if "rest_length" in config:
                self.rest_length = validate_finite_scalar(
                    config["rest_length"], name="rest_length"
                )
            return True
        except (ValueError, TypeError):
            return False


@njit(cache=True)
def _compute_spring_tether_force(
    positions: np.ndarray,
    center: np.ndarray,
    stiffness: float,
) -> np.ndarray:
    n = positions.shape[0]
    d = positions.shape[1]
    result = np.zeros_like(positions)
    for i in range(n):
        for k in range(d):
            result[i, k] = -stiffness * (positions[i, k] - center[k])
    return result


@njit(cache=True)
def _apply_spring_tether_constraints(
    positions: np.ndarray,
    center: np.ndarray,
    rest_length: float,
) -> np.ndarray:
    n = positions.shape[0]
    d = positions.shape[1]
    updated = positions.copy()
    for i in range(n):
        dist_sq = 0.0
        for k in range(d):
            diff = positions[i, k] - center[k]
            dist_sq += diff * diff
        dist = np.sqrt(dist_sq)
        safe = dist if dist >= 1e-10 else 1e-10
        corr = rest_length - dist
        for k in range(d):
            updated[i, k] += ((positions[i, k] - center[k]) / safe) * corr
    return updated
