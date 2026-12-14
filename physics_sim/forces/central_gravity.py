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

# The pull is G*M*m/r^2, softened over this distance in meters: r^2 becomes r^2 + SOFTENING^2.
#
# Without softening, the pull grows without limit towards the center. A step takes 1/60 s, so
# a ball that comes close gets that huge pull for a whole step, although it would really pass
# the center in a fraction of it. It is flung out with energy from nowhere, and with many
# balls the speeds run away until the numbers overflow.
#
# 0.3 m is a compromise. With 0.1 m, balls still gain a lot of energy around a heavy center
# (7 times the right speed with a mass of 50). More than 0.3 m changes orbits further out:
# they are no longer closed ellipses, but turn a little with every lap.
#
# The potential energy has to be softened the same way, or total energy isn't conserved.
SOFTENING = 0.3


class CentralGravityForce(Force):
    def __init__(
        self,
        center: np.ndarray | Sequence[float] = (10.0, 5.0),
        center_mass: float = 2,
        gravitational_constant: float = 1.0,
    ):
        super().__init__("CentralGravity")
        self.center = validate_vector(
            center, expected_dims=SUPPORTED_DIMENSIONS, name="center"
        )
        self.center_mass = validate_finite_scalar(center_mass, name="center_mass")
        self.G = validate_finite_scalar(
            gravitational_constant, name="gravitational_constant"
        )

    @classmethod
    def get_name(cls) -> str:
        return "CentralGravity"

    @classmethod
    def get_description(cls) -> str:
        return "Pulls every ball towards one point, like a planet or a star."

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
        return _compute_central_gravity_force(
            positions=pos,
            masses=masses,
            center=center,
            center_mass=self.center_mass,
            G=self.G,
        )

    def get_potential_energy_contribution(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        **kwargs,
    ) -> float:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"Invalid positions shape: {pos.shape}")
        center = validate_vector(
            self.center, expected_dims=(pos.shape[1],), name="center"
        )
        if pos.shape[0] == 0:
            return 0.0
        return _compute_central_gravity_potential(
            positions=pos,
            masses=masses,
            center=center,
            center_mass=self.center_mass,
            G=self.G,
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
            "center_mass": {
                "type": "float",
                "default": 2,
                "min": 1.0,
                "max": 1e12,
                "label": "Center Mass (kg)",
            },
            "gravitational_constant": {
                "type": "float",
                "default": 1.0,
                "min": 1e-6,
                "max": 100.0,
                "label": "G",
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
            "center_mass": {
                "type": "float",
                "default": float(self.center_mass),
                "min": 1.0,
                "max": 1e12,
                "label": "Center Mass (kg)",
            },
            "gravitational_constant": {
                "type": "float",
                "default": float(self.G),
                "min": 1e-6,
                "max": 100.0,
                "label": "G",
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
            if "center_mass" in config:
                self.center_mass = validate_finite_scalar(
                    config["center_mass"], name="center_mass"
                )
            if "gravitational_constant" in config:
                self.G = validate_finite_scalar(
                    config["gravitational_constant"], name="gravitational_constant"
                )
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
                "kind": "circle",
                "position": c.tolist(),
                "radius": max(min(1, (self.G * self.center_mass) / 20), 0.1),
                "color": (60, 60, 60),
            },
            {
                "kind": "text",
                "position": c.tolist(),
                "text": f"M={self.center_mass}",
                "color": (30, 30, 30),
                "size": 10,
            },
        ]
        return {"overlays": overlays}


@njit(cache=True)
def _compute_central_gravity_force(
    positions: np.ndarray,
    masses: np.ndarray,
    center: np.ndarray,
    center_mass: float,
    G: float,
) -> np.ndarray:
    n = positions.shape[0]
    d = positions.shape[1]
    result = np.zeros_like(positions)

    for i in range(n):
        r2 = SOFTENING**2
        for k in range(d):
            diff = center[k] - positions[i, k]
            r2 += diff * diff
        pull = G * center_mass * masses[i] / (r2 * np.sqrt(r2))
        for k in range(d):
            result[i, k] = (center[k] - positions[i, k]) * pull

    return result


@njit(cache=True)
def _compute_central_gravity_potential(
    positions: np.ndarray,
    masses: np.ndarray,
    center: np.ndarray,
    center_mass: float,
    G: float,
) -> float:
    n = positions.shape[0]
    d = positions.shape[1]
    energy = 0.0

    for i in range(n):
        r2 = SOFTENING**2
        for k in range(d):
            diff = center[k] - positions[i, k]
            r2 += diff * diff
        energy -= G * center_mass * masses[i] / np.sqrt(r2)

    return energy
