import numpy as np


def to_python(values: np.ndarray) -> list:
    """Convert a whole column at once: floats for 1D arrays, tuples for 2D ones."""
    rows = values.tolist()
    return list(map(tuple, rows)) if values.ndim == 2 else rows
