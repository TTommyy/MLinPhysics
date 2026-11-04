from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .entity import Entity
from .force import Force
from .validation import validate_bounds


class PhysicsEngine(ABC):
    """Abstract base class for physics engine implementations."""

    def __init__(
        self,
        bounds: tuple[float, ...],
        friction_enabled: bool = True,
        bhv: bool = True,
    ):
        validated_bounds = validate_bounds(bounds)
        self.bounds: tuple[float, ...] = validated_bounds
        self._dimensions: int = len(validated_bounds)
        self.friction_enabled = friction_enabled
        self.forces: list[Force] = []

    @property
    def dimensions(self) -> int:
        """Read-only spatial dimensionality of the simulation (2 or 3)."""
        return self._dimensions

    @abstractmethod
    def add_entity(self, entity: Entity) -> None:
        """Add an entity to the physics simulation."""
        pass

    @abstractmethod
    def remove_entity(self, entity_id: str) -> None:
        """Remove an entity from the physics simulation."""
        pass

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance the physics simulation by dt seconds."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Remove all entities from the simulation."""
        pass

    def add_force(self, force) -> None:
        """Add a force to the simulation."""
        self.forces.append(force)

    def remove_force(self, force) -> None:
        """Remove a force from the simulation."""
        if force in self.forces:
            self.forces.remove(force)

    def get_forces(self) -> list:
        """Get all forces that apply"""
        return self.forces

    def clear_forces(self) -> None:
        """Remove all forces from the simulation."""
        self.forces.clear()

    @abstractmethod
    def pause(self) -> None:
        """Pause the physics simulation."""
        pass

    @abstractmethod
    def is_paused(self) -> bool:
        """Check if physics simulation is paused."""
        pass

    @abstractmethod
    def get_supported_entity_types(self) -> list[type]:
        """Get list of entity classes supported by this engine."""
        pass

    @abstractmethod
    def get_render_data(self) -> list[dict]:
        """Get rendering data for all entities."""
        pass

    @abstractmethod
    def get_inventory_data(self) -> list[dict]:
        """Get detailed physics data for UI display."""
        pass

    @abstractmethod
    def get_entity_for_editing(self, entity_id: str) -> Entity | None:
        """Create temporary entity object for editing."""
        pass

    @abstractmethod
    def update_entity_from_object(self, entity: Entity) -> bool:
        """Update array data from modified entity object."""
        pass

    @abstractmethod
    def get_energies(self) -> dict[str, float]:
        """Calculate total kinetic and potential energy in the system."""
        pass

    @abstractmethod
    def get_forces_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        """Compute vector field and overlays for active forces at sample points."""
        pass
