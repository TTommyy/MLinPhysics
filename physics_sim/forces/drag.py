from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from physics_sim.core import Force
from physics_sim.core.validation import (
    SUPPORTED_DIMENSIONS,
    is_bool_like,
    validate_finite_scalar,
)


@njit(cache=True)
def _compute_drag_linear(
    velocities: np.ndarray,
    speeds: np.ndarray,
    drag_coeffs: np.ndarray,
    cross_sections: np.ndarray,
) -> np.ndarray:
    """JIT-compiled linear drag kernel."""
    result = np.zeros_like(velocities)
    mask = speeds[:, 0] > 0.001

    if mask.sum() == 0:
        return result

    k = drag_coeffs[mask] * cross_sections[mask]
    result[mask] = velocities[mask] * -k[:, np.newaxis]

    return result


@njit(cache=True)
def _compute_drag_quadratic(
    velocities: np.ndarray,
    speeds: np.ndarray,
    fluid_density: float,
    drag_coeffs: np.ndarray,
    cross_sections: np.ndarray,
) -> np.ndarray:
    """JIT-compiled quadratic drag kernel."""
    result = np.zeros_like(velocities)
    mask = speeds[:, 0] > 0.001

    if mask.sum() == 0:
        return result

    magnitude = (
        0.5
        * fluid_density
        * (speeds[mask] ** 2)
        * drag_coeffs[mask, np.newaxis]
        * cross_sections[mask, np.newaxis]
    )
    direction = velocities[mask] / speeds[mask]
    result[mask] = direction * (-magnitude)

    return result


class DragForce(Force):
    """Air resistance / drag force (2D and 3D)."""

    def __init__(self, fluid_density: float = 1.225, linear: bool = True):
        super().__init__("Drag")
        self.fluid_density = validate_finite_scalar(
            fluid_density, name="fluid_density"
        )
        if not is_bool_like(linear):
            raise ValueError(f"linear must be a bool, got {linear!r}")
        self.linear = bool(linear)

    @classmethod
    def get_name(cls) -> str:
        return "Drag"

    @classmethod
    def get_description(cls) -> str:
        return "Slows balls down, as air does."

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
        vel = np.asarray(velocities, dtype=np.float64)
        if vel.ndim != 2 or vel.shape[1] not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Invalid velocities shape: {vel.shape}")
        if vel.shape[0] == 0:
            return np.zeros_like(vel)

        drag_coeffs = np.asarray(
            kwargs.get("drag_coeffs", np.ones(len(vel), dtype=np.float64)),
            dtype=np.float64,
        )
        cross_sections = np.asarray(
            kwargs.get("cross_sections", np.ones(len(vel), dtype=np.float64)),
            dtype=np.float64,
        )

        speeds = np.linalg.norm(vel, axis=1, keepdims=True)

        if self.linear:
            return _compute_drag_linear(
                vel,
                speeds,
                drag_coeffs,
                cross_sections,
            )
        return _compute_drag_quadratic(
            vel,
            speeds,
            self.fluid_density,
            drag_coeffs,
            cross_sections,
        )

    @classmethod
    def is_unique(cls) -> bool:
        return True

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        return {
            "fluid_density": {
                "type": "float",
                "default": 1.225,
                "min": 0.1,
                "max": 10.0,
                "label": "Fluid Density (kg/m³)",
            },
            "linear": {
                "type": "bool",
                "default": True,
                "label": "Linear Model",
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "fluid_density": {
                "type": "float",
                "default": float(self.fluid_density),
                "min": 0.1,
                "max": 10.0,
                "label": "Fluid Density (kg/m³)",
            },
            "linear": {
                "type": "bool",
                "default": bool(self.linear),
                "label": "Linear Model",
            },
        }

    def update_parameters(self, config: dict[str, Any]) -> bool:
        try:
            if "fluid_density" in config:
                self.fluid_density = validate_finite_scalar(
                    config["fluid_density"], name="fluid_density"
                )
            if "linear" in config:
                self.linear = bool(config["linear"])
            return True
        except (ValueError, TypeError):
            return False

    def __repr__(self) -> str:
        mode = "linear" if self.linear else "quadratic"
        return f"DragForce(fluid_density={self.fluid_density}, mode={mode})"
