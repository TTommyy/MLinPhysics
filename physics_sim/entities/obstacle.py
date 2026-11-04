from typing import Any

import numpy as np

from physics_sim.core import Entity
from physics_sim.core.validation import (
    is_bool_like,
    validate_finite_scalar,
    validate_positive_finite,
    validate_vector,
)


class RectangleObstacle(Entity):
    """A static rectangular (2D) or axis-aligned box (3D) obstacle."""

    def __init__(
        self,
        position: np.ndarray | Any,
        width: float,
        height: float,
        color: tuple[int, int, int] = (100, 100, 100),
        entity_id: str | None = None,
        friction_coefficient: float = 0.2,
        depth: float | None = None,
    ):
        # Allow 4th positional scalar argument to act as depth if depth wasn't passed by keyword
        if (
            depth is None
            and isinstance(color, (int, float, np.number))
            and not is_bool_like(color)
        ):
            depth = color
            color = (100, 100, 100)

        pos = validate_vector(position, expected_dims=(2, 3), name="position")
        w = validate_positive_finite(width, name="width")
        h = validate_positive_finite(height, name="height")
        fric = validate_finite_scalar(friction_coefficient, name="friction_coefficient")

        dim = pos.shape[0]
        if dim == 2:
            if depth is not None:
                raise ValueError("2D RectangleObstacle cannot specify depth")
            validated_depth: float | None = None
        else:
            validated_depth = validate_positive_finite(depth, name="depth")

        super().__init__(entity_id)

        self.position = pos
        self.width = w
        self.height = h
        self.depth: float | None = validated_depth
        self.color = color
        self.static = True
        self._friction_coefficient = fric

    @property
    def friction_coefficient(self) -> float:
        return self._friction_coefficient

    @friction_coefficient.setter
    def friction_coefficient(self, value: float):
        self._friction_coefficient = value

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        """Get default settable parameters for RectangleObstacle creation."""
        params: dict[str, dict[str, Any]] = {
            "width": {
                "type": "float",
                "default": 2.0,
                "min": 0.1,
                "max": 10.0,
                "label": "Width",
            },
            "height": {
                "type": "float",
                "default": 0.3,
                "min": 0.1,
                "max": 10.0,
                "label": "Height",
            },
        }
        if dimensions == 3:
            params["depth"] = {
                "type": "float",
                "default": 1.0,
                "min": 0.1,
                "max": 10.0,
                "label": "Depth",
            }
        params["color"] = {
            "type": "color",
            "default": (100, 100, 100),
            "label": "Color",
        }
        params["friction_coefficient"] = {
            "type": "float",
            "default": 0.2,
            "min": 0.0,
            "max": 1.0,
            "label": "Friction Coefficient",
        }
        return params

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        """Get metadata for all editable RectangleObstacle parameters."""
        pos_arr = np.asarray(self.position)
        dim = pos_arr.shape[0] if pos_arr.ndim == 1 else 2
        pos_label = "Position [x, y, z]" if dim == 3 else "Position [x, y]"

        params: dict[str, dict[str, Any]] = {
            "position": {
                "type": "vector",
                "default": pos_arr.tolist(),
                "label": pos_label,
            },
            "width": {
                "type": "float",
                "default": self.width,
                "min": 0.1,
                "max": 10.0,
                "label": "Width",
            },
            "height": {
                "type": "float",
                "default": self.height,
                "min": 0.1,
                "max": 10.0,
                "label": "Height",
            },
        }
        if dim == 3 and self.depth is not None:
            params["depth"] = {
                "type": "float",
                "default": self.depth,
                "min": 0.1,
                "max": 10.0,
                "label": "Depth",
            }
        params["color"] = {
            "type": "color",
            "default": self.color,
            "label": "Color",
        }
        params["friction_coefficient"] = {
            "type": "float",
            "default": self.friction_coefficient,
            "min": 0.0,
            "max": 1.0,
            "label": "Friction Coefficient",
        }
        return params

    def update_physics_data(self, config: dict[str, Any]) -> bool:
        """Update obstacle parameters from config dict."""
        try:
            if "position" in config:
                self.position = np.array(config["position"], dtype=np.float64)
            if "width" in config:
                self.width = float(config["width"])
            if "height" in config:
                self.height = float(config["height"])
            if "depth" in config:
                self.depth = (
                    None if config["depth"] is None else float(config["depth"])
                )
            if "color" in config:
                self.color = config["color"]
            if "friction_coefficient" in config:
                self.friction_coefficient = float(config["friction_coefficient"])
            return True
        except (ValueError, TypeError):
            return False

    @classmethod
    def create_wall(
        cls,
        x: float,
        y: float,
        width: float,
        height: float,
        z: float | None = None,
        depth: float | None = None,
    ) -> "RectangleObstacle":
        """Factory method: Create a wall obstacle."""
        if z is not None:
            return cls(
                position=np.array([x, y, z], dtype=np.float64),
                width=width,
                height=height,
                depth=depth,
                color=(80, 80, 80),
            )
        return cls(
            position=np.array([x, y], dtype=np.float64),
            width=width,
            height=height,
            color=(80, 80, 80),
        )


class CircleObstacle(Entity):
    """A static circular (2D) or spherical (3D) obstacle."""

    def __init__(
        self,
        position: np.ndarray | Any,
        radius: float,
        color: tuple[int, int, int] = (100, 100, 100),
        entity_id: str | None = None,
        friction_coefficient: float = 0.2,
    ):
        pos = validate_vector(position, expected_dims=(2, 3), name="position")
        rad = validate_positive_finite(radius, name="radius")
        fric = validate_finite_scalar(friction_coefficient, name="friction_coefficient")

        super().__init__(entity_id)
        self.position = pos
        self.radius = rad
        self.color = color
        self.static = True
        self._friction_coefficient = fric

    @property
    def friction_coefficient(self) -> float:
        return self._friction_coefficient

    @friction_coefficient.setter
    def friction_coefficient(self, value: float):
        self._friction_coefficient = value

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        """Get default settable parameters for CircleObstacle creation."""
        return {
            "radius": {
                "type": "float",
                "default": 1.0,
                "min": 0.1,
                "max": 5.0,
                "label": "Radius",
            },
            "color": {
                "type": "color",
                "default": (100, 100, 100),
                "label": "Color",
            },
            "friction_coefficient": {
                "type": "float",
                "default": 0.2,
                "min": 0.0,
                "max": 1.0,
                "label": "Friction Coefficient",
            },
        }

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        """Get metadata for all editable CircleObstacle parameters."""
        pos_arr = np.asarray(self.position)
        dim = pos_arr.shape[0] if pos_arr.ndim == 1 else 2
        pos_label = "Position [x, y, z]" if dim == 3 else "Position [x, y]"
        return {
            "position": {
                "type": "vector",
                "default": pos_arr.tolist(),
                "label": pos_label,
            },
            "radius": {
                "type": "float",
                "default": self.radius,
                "min": 0.1,
                "max": 5.0,
                "label": "Radius",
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
        }

    def update_physics_data(self, config: dict[str, Any]) -> bool:
        """Update obstacle parameters from config dict."""
        try:
            if "position" in config:
                self.position = np.array(config["position"], dtype=np.float64)
            if "radius" in config:
                self.radius = float(config["radius"])
            if "color" in config:
                self.color = config["color"]
            if "friction_coefficient" in config:
                self.friction_coefficient = float(config["friction_coefficient"])
            return True
        except (ValueError, TypeError):
            return False
