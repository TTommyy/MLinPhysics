import math
from typing import Any

import numpy as np

from physics_sim.core import PhysicalEntity
from physics_sim.core.validation import (
    is_bool_like,
    validate_angular_value,
    validate_finite_scalar,
    validate_positive_finite,
    validate_vector,
)


class Ball(PhysicalEntity):
    """A spherical entity with physical properties (circle in 2D, sphere in 3D)."""

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        radius: float = 0.5,
        mass: float = 1.0,
        color: tuple[int, int, int] = (255, 0, 0),
        restitution: float = 1.0,
        drag_coefficient: float = 0.47,
        entity_id: str | None = None,
        friction_coefficient: float = 0.5,
        enable_rotation: bool = False,
        angular_velocity: float | np.ndarray | None = None,
        orientation: float | np.ndarray | None = None,
    ):
        pos = validate_vector(position, expected_dims=(2, 3), name="position")
        dim = pos.shape[0]
        vel = validate_vector(velocity, expected_dims=(dim,), name="velocity")
        rad = validate_positive_finite(radius, name="radius")
        m = validate_positive_finite(mass, name="mass")
        rest = validate_finite_scalar(restitution, name="restitution")
        drag = validate_finite_scalar(drag_coefficient, name="drag_coefficient")
        fric = validate_finite_scalar(friction_coefficient, name="friction_coefficient")

        if not is_bool_like(enable_rotation):
            raise ValueError(
                f"enable_rotation must be a bool, got {enable_rotation!r}"
            )

        ang_vel = validate_angular_value(
            angular_velocity, dimensions=dim, name="angular_velocity"
        )
        orient = validate_angular_value(
            orientation, dimensions=dim, name="orientation"
        )

        super().__init__(pos, vel, m, entity_id)
        self._radius = rad
        self.color = color
        self.restitution = rest
        self._drag_coefficient = drag
        self._acceleration = np.zeros(dim, dtype=np.float64)
        self._cross_sectional_area = self._calculate_cross_sectional_area()
        self._friction_coefficient = fric
        self.enable_rotation: bool = bool(enable_rotation)
        self.angular_velocity: float | np.ndarray = ang_vel
        self.orientation: float | np.ndarray = orient

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float):
        self._radius = value
        self._cross_sectional_area = self._calculate_cross_sectional_area()

    @property
    def friction_coefficient(self) -> float:
        return self._friction_coefficient

    @friction_coefficient.setter
    def friction_coefficient(self, value: float):
        self._friction_coefficient = value

    @property
    def drag_coefficient(self) -> float:
        return self._drag_coefficient

    @drag_coefficient.setter
    def drag_coefficient(self, value: float):
        self._drag_coefficient = value

    @property
    def cross_sectional_area(self) -> float:
        return self._cross_sectional_area

    @property
    def moment_of_inertia(self) -> float:
        """Solid sphere moment of inertia: I = 2/5 * m * r^2."""
        return 0.4 * self.mass * (self._radius**2)

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        """Get default settable parameters for Ball creation."""
        vel_default = [10.0, 10.0, 0.0] if dimensions == 3 else [10.0, 10.0]
        params: dict[str, dict[str, Any]] = {
            "radius": {
                "type": "float",
                "default": 0.2,
                "min": 0.1,
                "max": 2.0,
                "label": "Radius",
            },
            "mass": {
                "type": "float",
                "default": 1.0,
                "min": 0.1,
                "max": 100.0,
                "label": "Mass (kg)",
            },
            "velocity": {
                "type": "vector",
                "default": vel_default,
                "label": "Velocity (m/s)",
            },
            "restitution": {
                "type": "float",
                "default": 1.0,
                "min": 0.0,
                "max": 1.0,
                "label": "Restitution",
            },
            "color": {
                "type": "color",
                "default": (155, 100, 100),
                "label": "Color",
            },
            "friction_coefficient": {
                "type": "float",
                "default": 0.5,
                "min": 0.0,
                "max": 1.0,
                "label": "Friction Coefficient",
            },
            "enable_rotation": {
                "type": "bool",
                "default": False,
                "label": "Enable Rotation",
            },
        }
        if dimensions == 3:
            params["angular_velocity"] = {
                "type": "vector",
                "default": [0.0, 0.0, 0.0],
                "label": "Angular Velocity [wx, wy, wz]",
            }
        else:
            params["angular_velocity"] = {
                "type": "float",
                "default": 0.0,
                "min": -100.0,
                "max": 100.0,
                "label": "Angular Velocity (rad/s)",
            }
        return params

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        """Get metadata for all editable Ball parameters."""
        pos_arr = np.asarray(self.position)
        vel_arr = np.asarray(self.velocity)
        dim = pos_arr.shape[0] if pos_arr.ndim == 1 else 2
        pos_label = "Position [x, y, z]" if dim == 3 else "Position [x, y]"

        params: dict[str, dict[str, Any]] = {
            "radius": {
                "type": "float",
                "default": self.radius,
                "min": 0.1,
                "max": 2.0,
                "label": "Radius",
            },
            "mass": {
                "type": "float",
                "default": self.mass,
                "min": 0.1,
                "max": 100.0,
                "label": "Mass (kg)",
            },
            "position": {
                "type": "vector",
                "default": pos_arr.tolist(),
                "label": pos_label,
            },
            "velocity": {
                "type": "vector",
                "default": vel_arr.tolist(),
                "label": "Velocity (m/s)",
            },
            "restitution": {
                "type": "float",
                "default": self.restitution,
                "min": 0.0,
                "max": 1.0,
                "label": "Restitution",
            },
            "color": {
                "type": "color",
                "default": self.color,
                "label": "Color",
            },
            "friction_coefficient": {
                "type": "float",
                "default": self.friction_coefficient,
                "min": 0.0,
                "max": 1.0,
                "label": "Friction Coefficient",
            },
            "drag_coefficient": {
                "type": "float",
                "default": self.drag_coefficient,
                "min": 0.0,
                "max": 5.0,
                "label": "Drag Coefficient",
            },
            "enable_rotation": {
                "type": "bool",
                "default": bool(self.enable_rotation),
                "label": "Enable Rotation",
            },
        }
        if dim == 3:
            params["angular_velocity"] = {
                "type": "vector",
                "default": np.asarray(self.angular_velocity).tolist(),
                "label": "Angular Velocity [wx, wy, wz]",
            }
            params["orientation"] = {
                "type": "vector",
                "default": np.asarray(self.orientation).tolist(),
                "label": "Orientation [ox, oy, oz]",
            }
        else:
            params["angular_velocity"] = {
                "type": "float",
                "default": float(self.angular_velocity),
                "min": -100.0,
                "max": 100.0,
                "label": "Angular Velocity (rad/s)",
            }
            params["orientation"] = {
                "type": "float",
                "default": float(self.orientation),
                "min": -1000.0,
                "max": 1000.0,
                "label": "Orientation (rad)",
            }
        return params

    def update_physics_data(self, config: dict[str, Any]) -> bool:
        """Update ball parameters from config dict."""
        try:
            if "radius" in config:
                self.radius = float(config["radius"])
            if "mass" in config:
                self.mass = float(config["mass"])
            if "position" in config:
                self.position = np.array(config["position"], dtype=np.float64)
            if "velocity" in config:
                self.velocity = np.array(config["velocity"], dtype=np.float64)
            if "restitution" in config:
                self.restitution = float(config["restitution"])
            if "color" in config:
                self.color = config["color"]
            if "friction_coefficient" in config:
                self.friction_coefficient = float(config["friction_coefficient"])
            if "drag_coefficient" in config:
                self.drag_coefficient = float(config["drag_coefficient"])
            if "enable_rotation" in config:
                self.enable_rotation = bool(config["enable_rotation"])
            dim = len(self.position) if hasattr(self.position, "__len__") else 2
            if "angular_velocity" in config:
                if dim == 3:
                    self.angular_velocity = np.array(
                        config["angular_velocity"], dtype=np.float64
                    )
                else:
                    self.angular_velocity = float(config["angular_velocity"])
            if "orientation" in config:
                if dim == 3:
                    self.orientation = np.array(config["orientation"], dtype=np.float64)
                else:
                    self.orientation = float(config["orientation"])
            return True
        except (ValueError, TypeError):
            return False

    @classmethod
    def create_cannonball(
        cls,
        position: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
    ) -> "Ball":
        """Factory method: Create a red cannonball with default properties."""
        if position is not None and velocity is None:
            pos_arr = np.asarray(position)
            if pos_arr.ndim == 1 and pos_arr.shape[0] == 3:
                velocity = np.array([10.0, 0.0, 15.0])
        elif velocity is not None and position is None:
            vel_arr = np.asarray(velocity)
            if vel_arr.ndim == 1 and vel_arr.shape[0] == 3:
                position = np.array([0.5, 0.5, 0.5])
        return cls(
            position=position if position is not None else np.array([0.5, 0.5]),
            velocity=velocity if velocity is not None else np.array([10.0, 15.0]),
            radius=0.5,
            mass=1.0,
            color=(255, 10, 10),
            restitution=1.0,
        )

    @classmethod
    def create_random(cls, bounds: tuple[float, ...]) -> "Ball":
        """Factory method: Create a ball with random properties."""
        import random

        pos = np.array(
            [random.uniform(0.5, b - 0.5) for b in bounds],
            dtype=np.float64,
        )
        vel = np.array(
            [random.uniform(-5, 5) for _ in bounds],
            dtype=np.float64,
        )
        return cls(
            position=pos,
            velocity=vel,
            radius=random.uniform(0.1, 0.3),
            mass=1.0,
            color=(
                random.randint(50, 255),
                random.randint(50, 255),
                random.randint(50, 255),
            ),
            restitution=random.uniform(0.7, 1.0),
        )

    def _calculate_cross_sectional_area(self):
        return math.pi * (self.radius**2)
