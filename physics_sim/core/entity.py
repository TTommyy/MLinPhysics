import uuid
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Entity(ABC):
    """Base class for all simulation entities."""

    def __init__(self, entity_id: str | None = None):
        if entity_id is not None:
            self.id = str(entity_id)
        else:
            self.id = uuid.uuid4().hex[:8]

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        """Get default settable parameters for entity creation."""
        return {}


class PhysicalEntity(Entity):
    """Base class for entities with physical properties."""

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        mass: float = 1.0,
        entity_id: str | None = None,
    ):
        super().__init__(entity_id)
        self.position = position
        self.velocity = velocity

        self.mass = mass
        self._applied_forces: list[
            tuple[str, np.ndarray]
        ] = []  # (force_name, force_vector)

    @property
    def drag_coefficient(self) -> float:
        """Coefficient of drag for air resistance calculations."""
        pass

    @property
    def cross_sectional_area(self) -> float:
        """Cross sectional area for drag force calculation"""
        pass

    @property
    def friction_coefficient(self) -> float:
        """Coefficient of friction for collision dampening."""
        return 0.0

    @property
    def thrust_enabled(self) -> bool:
        """Whether thrust/propulsion is currently enabled."""
        return False

    @property
    def thrust_vector(self) -> np.ndarray:
        """Current thrust force vector."""
        dim = len(self.position) if hasattr(self.position, "__len__") else 2
        return np.zeros(dim, dtype=np.float64)

    def track_force(self, force_name: str, force_vector: np.ndarray):
        """Record a force application for data collection."""
        self._applied_forces.append((force_name, force_vector))

    def clear_force_tracking(self):
        """Clear tracked forces (called each frame)."""
        self._applied_forces.clear()

    @abstractmethod
    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        """Get metadata for all editable parameters."""
        pass

    @abstractmethod
    def update_physics_data(self, config: dict[str, Any]) -> bool:
        """Update entity parameters from config dict."""
        pass
