from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit

from physics_sim.core import Force
from physics_sim.core.validation import SUPPORTED_DIMENSIONS, validate_vector


@njit(cache=True)
def _compute_linear_gravity_force(
    masses: np.ndarray,
    acceleration: np.ndarray,
) -> np.ndarray:
    """JIT-compiled kernel for linear gravity calculation."""
    return acceleration * masses[:, np.newaxis]


@njit(cache=True)
def _compute_linear_gravity_potential_energy(
    positions: np.ndarray,
    masses: np.ndarray,
    g_magnitude: float,
) -> float:
    """JIT-compiled kernel for potential energy calculation along last axis."""
    heights = positions[:, -1]
    return float(np.sum(masses * g_magnitude * heights))


class LinearGravityForce(Force):
    """Global gravitational force (F = m * g).

    When ``acceleration=None``, resolves to downward acceleration of magnitude
    9.81 along the last spatial axis ([0, -9.81] in 2D, [0, 0, -9.81] in 3D).
    """

    def __init__(self, acceleration: np.ndarray | Sequence[float] | None = None):
        super().__init__("LinearGravityForce")
        if acceleration is None:
            self._acceleration: np.ndarray | None = None
            self._resolved_dim: int = 2
        else:
            self._acceleration = validate_vector(
                acceleration, expected_dims=SUPPORTED_DIMENSIONS, name="acceleration"
            )
            self._resolved_dim = int(self._acceleration.shape[0])

    @staticmethod
    def _default_acceleration(dimensions: int) -> np.ndarray:
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        acc = np.zeros(dimensions, dtype=np.float64)
        acc[-1] = -9.81
        return acc

    def _resolve_acceleration(self, dimensions: int) -> np.ndarray:
        self.validate_for_dimensions(dimensions)
        if self._acceleration is not None:
            return np.asarray(self._acceleration, dtype=np.float64)
        return self._default_acceleration(dimensions)

    @property
    def acceleration(self) -> np.ndarray:
        if self._acceleration is not None:
            return self._acceleration
        return self._default_acceleration(self._resolved_dim)

    @acceleration.setter
    def acceleration(self, value: np.ndarray | Sequence[float] | None) -> None:
        if value is None:
            self._acceleration = None
        else:
            self._acceleration = np.asarray(value, dtype=np.float64)

    @property
    def g_magnitude(self) -> float:
        acc = self.acceleration
        return -float(acc[-1])

    def set_dimensions(self, dimensions: int) -> None:
        if self._acceleration is None:
            self._resolved_dim = dimensions

    def validate_for_dimensions(self, dimensions: int) -> None:
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        if self._acceleration is not None:
            validate_vector(
                self._acceleration,
                expected_dims=(dimensions,),
                name="acceleration",
            )

    @classmethod
    def get_name(cls) -> str:
        return "LinearGravityForce"

    @classmethod
    def get_description(cls) -> str:
        return "Accelerates every ball in the same direction."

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
        d = pos.shape[1]
        acc = self._resolve_acceleration(d)
        if pos.shape[0] == 0:
            return np.zeros((0, d), dtype=np.float64)
        return _compute_linear_gravity_force(masses, acc)

    def get_potential_energy_contribution(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        **kwargs,
    ) -> float:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Invalid positions shape: {pos.shape}")
        d = pos.shape[1]
        acc = self._resolve_acceleration(d)
        if pos.shape[0] == 0:
            return 0.0
        g_mag = -float(acc[-1])
        return _compute_linear_gravity_potential_energy(
            positions=pos, masses=masses, g_magnitude=g_mag
        )

    @classmethod
    def is_unique(cls) -> bool:
        return True

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        default_acc = [0.0, 0.0, -9.81] if dimensions == 3 else [0.0, -9.81]
        label = (
            "acceleration [x, y, z]" if dimensions == 3 else "acceleration [x, y]"
        )
        return {
            "acceleration": {
                "type": "vector",
                "default": default_acc,
                "label": label,
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        acc = self.acceleration
        label = (
            "acceleration [x, y, z]" if len(acc) == 3 else "acceleration [x, y]"
        )
        return {
            "acceleration": {
                "type": "vector",
                "default": acc.tolist(),
                "label": label,
            },
        }

    def update_parameters(self, config: dict[str, Any]) -> bool:
        try:
            if "acceleration" in config:
                self._acceleration = validate_vector(
                    config["acceleration"],
                    expected_dims=SUPPORTED_DIMENSIONS,
                    name="acceleration",
                )
                self._resolved_dim = int(self._acceleration.shape[0])
            return True
        except (ValueError, TypeError, IndexError):
            return False

    def __repr__(self) -> str:
        return f"LinearGravityForce(acceleration={self.acceleration})"

    def get_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        if (
            sample_points is not None
            and isinstance(sample_points, np.ndarray)
            and sample_points.ndim == 2
            and sample_points.shape[1] in SUPPORTED_DIMENSIONS
        ):
            self.validate_for_dimensions(sample_points.shape[1])
        return {}
