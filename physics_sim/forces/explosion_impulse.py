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


class ExplosionImpulseForce(Force):
    def __init__(
        self,
        center: np.ndarray | Sequence[float] = (10.0, 5.0),
        peak_impulse: float = 50.0,
        duration: float = 0.3,
        falloff: float = 1.0,
    ) -> None:
        super().__init__("Explosion")
        self.center = validate_vector(
            center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        self.peak_impulse = validate_finite_scalar(peak_impulse, name="peak_impulse")
        self.duration = max(
            1e-6, validate_finite_scalar(duration, name="duration")
        )
        self.falloff = max(0.0, validate_finite_scalar(falloff, name="falloff"))
        self._time = 0.0

    @classmethod
    def get_name(cls) -> str:
        return "Explosion"

    @classmethod
    def get_description(cls) -> str:
        return "Pushes balls away from a point once, when it is turned on."

    @classmethod
    def is_unique(cls) -> bool:
        return False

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

        if dt > 0:
            self._time += dt
        if self._time > self.duration or pos.shape[0] == 0:
            return np.zeros_like(pos)

        return _compute_explosion_impulse_force(
            positions=pos,
            center=center,
            peak_impulse=self.peak_impulse,
            duration=self.duration,
            falloff=self.falloff,
            time=self._time,
            dt=dt,
        )

    def get_runtime_state(self) -> dict[str, float]:
        return {"time": float(self._time)}

    def set_runtime_state(self, state: dict[str, float]) -> None:
        time = validate_finite_scalar(state.get("time", 0.0), name="time")
        if time < 0.0:
            raise ValueError(f"time must be >= 0, got {time}")
        self._time = time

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
        t_norm = max(0.0, 1.0 - self._time / self.duration)
        overlays = [
            {
                "kind": "circle",
                "position": c.tolist(),
                "radius": max(0.2, (self.peak_impulse * t_norm) / 25.0),
                "color": (160, 60, 60),
            }
        ]
        return {"overlays": overlays}

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        center_default = [10.0, 5.0, 5.0] if dimensions == 3 else [10.0, 5.0]
        return {
            "center": {
                "type": "vector",
                "default": center_default,
                "label": "Center",
            },
            "peak_impulse": {
                "type": "float",
                "default": 50.0,
                "min": 0.0,
                "max": 500.0,
                "label": "Peak impulse",
            },
            "duration": {
                "type": "float",
                "default": 0.3,
                "min": 0.05,
                "max": 5.0,
                "label": "Duration (s)",
            },
            "falloff": {
                "type": "float",
                "default": 1.0,
                "min": 0.0,
                "max": 3.0,
                "label": "Radial falloff",
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "center": {
                "type": "vector",
                "default": np.asarray(self.center).tolist(),
                "label": "Center",
            },
            "peak_impulse": {
                "type": "float",
                "default": float(self.peak_impulse),
                "min": 0.0,
                "max": 500.0,
                "label": "Peak impulse",
            },
            "duration": {
                "type": "float",
                "default": float(self.duration),
                "min": 0.05,
                "max": 5.0,
                "label": "Duration (s)",
            },
            "falloff": {
                "type": "float",
                "default": float(self.falloff),
                "min": 0.0,
                "max": 3.0,
                "label": "Radial falloff",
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
            if "peak_impulse" in config:
                self.peak_impulse = validate_finite_scalar(
                    config["peak_impulse"], name="peak_impulse"
                )
            if "duration" in config:
                self.duration = max(
                    1e-6, validate_finite_scalar(config["duration"], name="duration")
                )
            if "falloff" in config:
                self.falloff = max(
                    0.0, validate_finite_scalar(config["falloff"], name="falloff")
                )
            return True
        except (ValueError, TypeError):
            return False


@njit(cache=True)
def _compute_explosion_impulse_force(
    positions: np.ndarray,
    center: np.ndarray,
    peak_impulse: float,
    duration: float,
    falloff: float,
    time: float,
    dt: float,
) -> np.ndarray:
    n = positions.shape[0]
    d = positions.shape[1]
    result = np.zeros_like(positions)

    if time > duration or n == 0:
        return result

    t_norm = 1.0 - time / duration
    if t_norm < 0.0:
        t_norm = 0.0

    impulse_mag = peak_impulse * t_norm
    safe_dt = dt if dt > 1e-6 else 1e-6

    for i in range(n):
        r2 = 0.0
        for k in range(d):
            diff = positions[i, k] - center[k]
            r2 += diff * diff
        safe_r2 = r2 if r2 >= 1e-10 else 1e-10
        safe_r = np.sqrt(safe_r2)
        falloff_term = safe_r**falloff if falloff != 0.0 else 1.0
        if falloff_term <= 1e-12:
            falloff_term = 1e-12
        magnitude = (impulse_mag / safe_dt) / falloff_term
        for k in range(d):
            result[i, k] = ((positions[i, k] - center[k]) / safe_r) * magnitude

    return result
