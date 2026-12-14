import numpy as np

from .constants import INITIAL_CAPACITY
from .types import EntityType


def _resize_zero(arr: np.ndarray, new_shape: tuple[int, ...] | int) -> np.ndarray:
    out = np.zeros(new_shape, dtype=arr.dtype)
    old_n = arr.shape[0]
    out[:old_n] = arr
    return out


class StorageMixin:
    _dimensions: int

    def __init__(self) -> None:
        self._n_entities: int = 0
        self._capacity: int = INITIAL_CAPACITY
        d = self._dimensions

        self._prev_positions: np.ndarray = np.zeros(
            (self._capacity, d), dtype=np.float64
        )
        self._positions: np.ndarray = np.zeros((self._capacity, d), dtype=np.float64)
        self._entity_types: np.ndarray = np.zeros(self._capacity, dtype=np.int32)
        self._is_static: np.ndarray = np.zeros(self._capacity, dtype=bool)

        self._dynamic_mask: np.ndarray = np.zeros(self._capacity, dtype=bool)
        self._velocities: np.ndarray = np.zeros((self._capacity, d), dtype=np.float64)
        self._accelerations: np.ndarray = np.zeros(
            (self._capacity, d), dtype=np.float64
        )
        self._masses: np.ndarray = np.zeros(self._capacity, dtype=np.float64)
        self._restitutions: np.ndarray = np.zeros(self._capacity, dtype=np.float64)
        self._drag_coeffs: np.ndarray = np.zeros(self._capacity, dtype=np.float64)
        self._cross_sections: np.ndarray = np.zeros(self._capacity, dtype=np.float64)
        self._friction_coeffs: np.ndarray = np.zeros(self._capacity, dtype=np.float64)

        self._enable_rotation: np.ndarray = np.zeros(self._capacity, dtype=bool)
        ang_shape: tuple[int, ...] = (
            (self._capacity, 3) if d == 3 else (self._capacity,)
        )
        self._angular_velocities: np.ndarray = np.zeros(ang_shape, dtype=np.float64)
        self._orientations: np.ndarray = np.zeros(ang_shape, dtype=np.float64)

        self._type_properties: dict[EntityType, dict] = {
            EntityType.BALL: {
                "radius": np.zeros(self._capacity, dtype=np.float64),
                "color": [None] * self._capacity,
            },
            EntityType.RECTANGLE_OBSTACLE: {
                "width": np.zeros(self._capacity, dtype=np.float64),
                "height": np.zeros(self._capacity, dtype=np.float64),
                "depth": [None] * self._capacity,
                "color": [None] * self._capacity,
                "friction_coefficient": np.zeros(self._capacity, dtype=np.float64),
            },
            EntityType.CIRCLE_OBSTACLE: {
                "radius": np.zeros(self._capacity, dtype=np.float64),
                "color": [None] * self._capacity,
                "friction_coefficient": np.zeros(self._capacity, dtype=np.float64),
            },
        }

        self._entity_ids: list[str | None] = [None] * self._capacity
        self._id_to_index: dict[str, int] = {}

        # Forces of the last step as (name, vectors), with one row per dynamic entity
        # of that step. ``_force_rows`` has each entity's row, or -1 if it has none.
        self._applied_forces: list[tuple[str, np.ndarray]] = []
        self._force_rows: np.ndarray = np.full(self._capacity, -1, dtype=np.int64)

    def _grow_arrays(self, min_additional: int = 1) -> None:
        new_capacity = max(self._capacity * 2, self._capacity + min_additional)
        d = self._dimensions
        ang_shape: tuple[int, ...] = (new_capacity, 3) if d == 3 else (new_capacity,)

        self._prev_positions = _resize_zero(self._prev_positions, (new_capacity, d))
        self._positions = _resize_zero(self._positions, (new_capacity, d))
        self._entity_types = _resize_zero(self._entity_types, new_capacity)
        self._is_static = _resize_zero(self._is_static, new_capacity)

        self._dynamic_mask = _resize_zero(self._dynamic_mask, new_capacity)
        self._velocities = _resize_zero(self._velocities, (new_capacity, d))
        self._accelerations = _resize_zero(self._accelerations, (new_capacity, d))
        self._masses = _resize_zero(self._masses, new_capacity)
        self._restitutions = _resize_zero(self._restitutions, new_capacity)
        self._drag_coeffs = _resize_zero(self._drag_coeffs, new_capacity)
        self._cross_sections = _resize_zero(self._cross_sections, new_capacity)
        self._friction_coeffs = _resize_zero(self._friction_coeffs, new_capacity)
        self._force_rows = _resize_zero(self._force_rows, new_capacity)

        self._enable_rotation = _resize_zero(self._enable_rotation, new_capacity)
        self._angular_velocities = _resize_zero(self._angular_velocities, ang_shape)
        self._orientations = _resize_zero(self._orientations, ang_shape)

        for _, props in self._type_properties.items():
            for key, arr in props.items():
                if isinstance(arr, np.ndarray):
                    props[key] = _resize_zero(arr, new_capacity)
                elif isinstance(arr, list):
                    props[key].extend([None] * (new_capacity - self._capacity))

        self._entity_ids.extend([None] * (new_capacity - self._capacity))

        self._capacity = new_capacity
