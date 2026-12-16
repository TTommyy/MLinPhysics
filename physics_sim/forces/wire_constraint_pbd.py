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


class WireConstraintPBDForce(Force):
    """PBD-style wire constraint that keeps entities at fixed distance from center."""

    def __init__(
        self,
        center: Sequence[float] | np.ndarray = (10.0, 5.0),
        radius: float = 2.5,
    ):
        super().__init__("WireConstraintPBD")
        self.center = validate_vector(
            center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        self.radius = validate_finite_scalar(radius, name="radius")

    @classmethod
    def get_name(cls) -> str:
        return "WireConstraintPBD"

    @classmethod
    def get_description(cls) -> str:
        return "Keeps every ball at the same distance from a point, like a bead on a ring."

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
        validate_vector(self.center, expected_dims=(pos.shape[1],), name="center")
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
        center = validate_vector(
            self.center, expected_dims=(pos.shape[1],), name="center"
        )
        if pos.shape[0] == 0:
            return pos.copy()
        return _project_wire_positions(
            positions=pos,
            center=center,
            radius=self.radius,
        )

    @classmethod
    def is_unique(cls) -> bool:
        return True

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
            "radius": {
                "type": "float",
                "default": 2.5,
                "min": 1.0,
                "max": 3.0,
                "label": "Wire Radius",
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
            "radius": {
                "type": "float",
                "default": float(self.radius),
                "min": 1.0,
                "max": 3.0,
                "label": "Wire Radius",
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
            if "radius" in config:
                self.radius = validate_finite_scalar(config["radius"], name="radius")
            return True
        except (ValueError, TypeError):
            return False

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
                "radius": float(self.radius),
                "color": (80, 80, 80),
            }
        ]
        return {"overlays": overlays}


@njit(cache=True)
def _project_wire_positions(
    positions: np.ndarray,
    center: np.ndarray,
    radius: float,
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
        corr = radius - dist
        for k in range(d):
            updated[i, k] += ((positions[i, k] - center[k]) / safe) * corr
    return updated
