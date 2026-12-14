from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np

from .ball_states import BallStates
from .entity import Entity
from .force import Force
from .scene_data import ImportReport, SceneData
from .validation import validate_bounds


class PhysicsEngine(ABC):
    """Abstract base class for physics engine implementations."""

    def __init__(
        self,
        bounds: tuple[float, ...],
        friction_enabled: bool = True,
        wall_friction: bool = True,
    ):
        """``wall_friction`` only matters while ``friction_enabled`` is true."""
        validated_bounds = validate_bounds(bounds)
        self.bounds: tuple[float, ...] = validated_bounds
        self._dimensions: int = len(validated_bounds)
        self.friction_enabled = friction_enabled
        self.wall_friction = wall_friction
        self.forces: list[Force] = []

    @property
    def dimensions(self) -> int:
        """Read-only spatial dimensionality of the simulation (2 or 3)."""
        return self._dimensions

    def create_empty(
        self, bounds: tuple[float, ...], friction_enabled: bool = True
    ) -> PhysicsEngine:
        """A new engine of the same kind, without entities and forces, not paused.

        It keeps ``wall_friction``.
        """
        return type(self)(
            bounds,
            friction_enabled=friction_enabled,
            wall_friction=self.wall_friction,
        )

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

    def add_force(self, force: Force) -> None:
        """Add a force to the simulation."""
        force.set_dimensions(self.dimensions)
        self.forces.append(force)

    def replace_force(self, old: Force, new: Force) -> None:
        """Put ``new`` in the place of ``old``. Raises ``ValueError`` if it isn't active."""
        if old not in self.forces:
            raise ValueError(f"Force isn't active in this engine: {old!r}")
        new.set_dimensions(self.dimensions)
        self.forces[self.forces.index(old)] = new

    def remove_force(self, force: Force) -> None:
        """Remove a force from the simulation."""
        if force in self.forces:
            self.forces.remove(force)

    def get_forces(self) -> list[Force]:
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
    def toggle_pause(self) -> None:
        """Pause if running, continue if paused."""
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
    def get_ball_states(self) -> BallStates:
        """Ids, positions and orientations of all balls, as copies in the same order."""
        pass

    @abstractmethod
    def get_inventory_data(self) -> list[dict]:
        """Get detailed physics data of the moving entities for UI display."""
        pass

    @abstractmethod
    def get_scene_inventory_data(self) -> list[dict]:
        """Get a short description of every entity, including obstacles."""
        pass

    @abstractmethod
    def get_entity_counts_by_type(self) -> dict[str, int]:
        """Number of entities of each type that is present."""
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

    @abstractmethod
    def export_scene(
        self,
        *,
        entity_ids: Iterable[str] | None = None,
        forces: Iterable[Force] | None = None,
        kind: str = "full",
        sim_time: float = 0.0,
        author: str = "",
    ) -> SceneData:
        """Snapshot of the given entities and forces. ``None`` means all of them."""
        pass

    @abstractmethod
    def import_scene(self, scene: SceneData, mode: str) -> ImportReport:
        """Load a scene. ``mode`` is ``"replace"`` or ``"merge"``.

        Raises before anything changes if the scene is invalid.
        """
        pass
