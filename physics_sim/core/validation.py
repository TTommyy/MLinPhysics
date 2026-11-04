"""Validation helpers for dimensions, vectors, scalars, and bounds."""

from __future__ import annotations

from typing import Any

import numpy as np

SUPPORTED_DIMENSIONS: tuple[int, int] = (2, 3)


def is_bool_like(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def validate_finite_scalar(value: Any, name: str = "value") -> float:
    """Validate that ``value`` is a finite real scalar (not bool or vector)."""
    if value is None or is_bool_like(value):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool:
            raise ValueError(
                f"{name} must be a scalar, got array with shape {value.shape}"
            )
        value = value.item()
    elif not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite scalar, got {type(value).__name__}")

    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float") from exc

    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval}")
    return fval


def validate_positive_finite(value: Any, name: str = "value") -> float:
    """Validate that ``value`` is a strictly positive finite scalar (> 0)."""
    fval = validate_finite_scalar(value, name=name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}")
    return fval


def validate_bounds(bounds: Any) -> tuple[float, ...]:
    """Validate simulation bounds: length 2 or 3, each component finite and > 0."""
    if bounds is None or is_bool_like(bounds) or isinstance(bounds, (str, bytes)):
        raise ValueError(f"bounds must be a 2-tuple or 3-tuple, got {bounds!r}")
    if isinstance(bounds, np.ndarray) and bounds.ndim != 1:
        raise ValueError(f"bounds must be 1D of length 2 or 3, got shape {bounds.shape}")
    try:
        items = tuple(bounds)
    except TypeError as exc:
        raise ValueError(f"bounds must be a sequence of length 2 or 3, got {bounds!r}") from exc

    if len(items) not in SUPPORTED_DIMENSIONS:
        raise ValueError(
            f"bounds must have length 2 or 3, got length {len(items)}"
        )

    validated = tuple(
        validate_positive_finite(comp, name=f"bounds[{idx}]")
        for idx, comp in enumerate(items)
    )
    return validated


def validate_vector(
    vec: Any,
    expected_dims: tuple[int, ...] = SUPPORTED_DIMENSIONS,
    name: str = "vector",
) -> np.ndarray:
    """Validate a 1D finite float64 vector whose length is in ``expected_dims``.

    Never pads or truncates.
    """
    if vec is None or is_bool_like(vec) or isinstance(vec, (str, bytes)):
        raise ValueError(f"{name} must be a 1D numeric vector, got {vec!r}")

    raw = np.asarray(vec)
    if raw.dtype == bool or raw.dtype.kind not in ("i", "u", "f"):
        # Allow object arrays of numbers if convertible and none are bools
        if raw.dtype == object:
            flat = raw.ravel().tolist()
            if any(is_bool_like(x) or isinstance(x, (str, bytes)) or x is None for x in flat):
                raise ValueError(f"{name} contains non-numeric elements")
        else:
            raise ValueError(f"{name} must be numeric, got dtype {raw.dtype}")

    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {raw.shape}")

    if raw.shape[0] not in expected_dims:
        raise ValueError(
            f"{name} length must be in {expected_dims}, got {raw.shape[0]}"
        )

    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} elements must be real numbers") from exc

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")

    return arr


def validate_angular_value(
    value: Any,
    dimensions: int,
    name: str = "angular_velocity",
) -> float | np.ndarray:
    """Validate angular velocity or orientation: scalar in 2D, 3-vector in 3D."""
    if dimensions == 2:
        if value is None:
            return 0.0
        return validate_finite_scalar(value, name=name)
    if dimensions == 3:
        if value is None:
            return np.zeros(3, dtype=np.float64)
        return validate_vector(value, expected_dims=(3,), name=name)
    raise ValueError(f"Unsupported dimensions: {dimensions}")
