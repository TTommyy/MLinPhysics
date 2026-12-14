from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Force(ABC):
    """Abstract base class for forces in the simulation.

    Forces can be global (apply to all entities) or entity-specific
    (apply only to entities with certain properties).
    """

    def __init__(self, name: str):
        self.name = name

    @classmethod
    def get_description(cls) -> str:
        """One sentence for the user about what this force does."""
        return ""

    def set_dimensions(self, dimensions: int) -> None:
        """Called by the engine the force is added to, with its dimensions (2 or 3).

        For defaults that depend on them. Values the user has chosen must stay.
        """
        return None

    def validate_for_dimensions(self, dimensions: int) -> None:
        """Validate that this force is compatible with ``dimensions`` (2 or 3).

        Raises ``ValueError`` if incompatible.
        """
        return None

    def apply_force(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        entity_types: np.ndarray,
        dt: float,
        **kwargs,
    ) -> np.ndarray:
        """Vectorized force calculation for batch of entities."""
        return np.zeros_like(positions, dtype=np.float64)

    def get_potential_energy_contribution(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        **kwargs,
    ) -> float:
        """Calculate potential energy contribution from this force."""
        return 0.0

    def apply_constraints(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        entity_types: np.ndarray,
        dt: float,
        **kwargs,
    ) -> np.ndarray | None:
        """Default: no-op. PBD constraints project positions."""
        return None

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Get force name"""
        pass

    @classmethod
    def is_unique(cls) -> bool:
        """Determine if only one instance of this force can exist."""
        return True

    @classmethod
    def get_default_parameters(cls, dimensions: int = 2) -> dict[str, dict[str, Any]]:
        """Get default settable parameters for force creation."""
        return {}

    def get_settable_parameters(self) -> dict[str, dict[str, Any]]:
        """Get metadata for all editable parameters with current values."""
        return {}

    def update_parameters(self, config: dict[str, Any]) -> bool:
        """Update force parameters from config dict."""
        return True

    def get_runtime_state(self) -> dict[str, float]:
        """State that changes while running and isn't an editable parameter."""
        return {}

    def set_runtime_state(self, state: dict[str, float]) -> None:
        """Restore state from ``get_runtime_state``. Raises ``ValueError`` if invalid."""
        return None

    def get_render_data(self, sample_points: np.ndarray) -> dict[str, Any]:
        """Optional render data for visualization overlays only."""
        return {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
