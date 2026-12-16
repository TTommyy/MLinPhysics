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


def _validate_vortex_axis(axis: Any) -> np.ndarray:
    arr = validate_vector(axis, expected_dims=(3,), name="axis")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("VortexForce axis must be non-zero")
    return arr


class VortexForce(Force):
    def __init__(
        self,
        center: np.ndarray | Sequence[float] = (10.0, 5.0),
        strength: float = 10.0,
        falloff: float = 1.0,
        axis: np.ndarray | Sequence[float] = (0.0, 0.0, 1.0),
    ) -> None:
        super().__init__("Vortex")
        self.center = validate_vector(
            center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        self.strength = validate_finite_scalar(strength, name="strength")
        self.falloff = max(0.0, validate_finite_scalar(falloff, name="falloff"))
        self._axis = _validate_vortex_axis(axis)

    @property
    def axis(self) -> np.ndarray:
        return self._axis

    @axis.setter
    def axis(self, value: np.ndarray | Sequence[float]) -> None:
        self._axis = _validate_vortex_axis(value)

    @classmethod
    def get_name(cls) -> str:
        return "Vortex"

    @classmethod
    def get_description(cls) -> str:
        return "Pushes balls around an axis, like a whirl."

    @classmethod
    def is_unique(cls) -> bool:
        return True

    def validate_for_dimensions(self, dimensions: int) -> None:
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        validate_vector(self.center, expected_dims=(dimensions,), name="center")
        _validate_vortex_axis(self._axis)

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
        axis_vec = _validate_vortex_axis(self._axis)
        axis_hat = axis_vec / float(np.linalg.norm(axis_vec))
        if pos.shape[0] == 0:
            return np.zeros_like(pos)
        return _compute_vortex_force(
            positions=pos,
            center=center,
            axis_hat=axis_hat,
            strength=self.strength,
            falloff=self.falloff,
        )

    def get_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        c = validate_vector(
            self.center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        _validate_vortex_axis(self._axis)
        if (
            sample_points is not None
            and isinstance(sample_points, np.ndarray)
            and sample_points.ndim == 2
            and sample_points.shape[1] in SUPPORTED_DIMENSIONS
        ):
            self.validate_for_dimensions(sample_points.shape[1])
        overlays = [
            {
                "kind": "circle",
                "position": c.tolist(),
                "radius": max(min(1.0, self.strength / 20.0), 0.2),
                "color": (60, 60, 120),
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
            "axis": {
                "type": "vector",
                "default": [0.0, 0.0, 1.0],
                "label": "Axis [x, y, z]",
            },
            "strength": {
                "type": "float",
                "default": 10.0,
                "min": 0.0,
                "max": 100.0,
                "label": "Strength",
            },
            "falloff": {
                "type": "float",
                "default": 1.0,
                "min": 0.0,
                "max": 3.0,
                "label": "Falloff (r^-p)",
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
            "axis": {
                "type": "vector",
                "default": self._axis.tolist(),
                "label": "Axis [x, y, z]",
            },
            "strength": {
                "type": "float",
                "default": float(self.strength),
                "min": 0.0,
                "max": 100.0,
                "label": "Strength",
            },
            "falloff": {
                "type": "float",
                "default": float(self.falloff),
                "min": 0.0,
                "max": 3.0,
                "label": "Falloff (r^-p)",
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
            if "axis" in config:
                self.axis = config["axis"]
            if "strength" in config:
                self.strength = validate_finite_scalar(
                    config["strength"], name="strength"
                )
            if "falloff" in config:
                self.falloff = max(
                    0.0, validate_finite_scalar(config["falloff"], name="falloff")
                )
            return True
        except (ValueError, TypeError):
            return False


@njit(cache=True)
def _compute_vortex_force(
    positions: np.ndarray,
    center: np.ndarray,
    axis_hat: np.ndarray,
    strength: float,
    falloff: float,
) -> np.ndarray:
    n = positions.shape[0]
    d = positions.shape[1]
    result = np.zeros_like(positions)

    ax = axis_hat[0]
    ay = axis_hat[1]
    az = axis_hat[2]

    for i in range(n):
        rx = positions[i, 0] - center[0]
        ry = positions[i, 1] - center[1]
        rz = positions[i, 2] - center[2] if d == 3 else 0.0

        r2 = rx * rx + ry * ry + rz * rz
        safe_r2 = r2 if r2 >= 1e-10 else 1e-10
        r = np.sqrt(safe_r2)

        # cross(axis_hat, r)
        tx = ay * rz - az * ry
        ty = az * rx - ax * rz
        tz = ax * ry - ay * rx

        if d == 2:
            tan_len = np.sqrt(tx * tx + ty * ty)
            safe_tan = tan_len if tan_len >= 1e-10 else 1e-10
            tx /= safe_tan
            ty /= safe_tan
        else:
            tan_len = np.sqrt(tx * tx + ty * ty + tz * tz)
            safe_tan = tan_len if tan_len >= 1e-10 else 1e-10
            tx /= safe_tan
            ty /= safe_tan
            tz /= safe_tan

        falloff_term = r**falloff if falloff != 0.0 else 1.0
        if falloff_term <= 1e-12:
            falloff_term = 1e-12

        magnitude = strength / falloff_term
        result[i, 0] = tx * magnitude
        result[i, 1] = ty * magnitude
        if d == 3:
            result[i, 2] = tz * magnitude

    return result
