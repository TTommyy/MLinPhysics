"""One blue ramp, light to dark, for how strong a force is (0..1)."""

import numpy as np

_STOPS = (0.0, 0.40, 0.75, 1.0)
_COLORS = ((0.718, 0.827, 0.965), (0.341, 0.596, 0.910), (0.145, 0.380, 0.706), (0.043, 0.165, 0.365))


def _glsl_ramp() -> str:
    colors = [f"vec3({r}, {g}, {b})" for r, g, b in _COLORS]
    _, a, b, _ = _STOPS
    return f"""
vec3 ramp(float t) {{
    return t < {a} ? mix({colors[0]}, {colors[1]}, t / {a})
        : t < {b} ? mix({colors[1]}, {colors[2]}, (t - {a}) / {b - a})
        : mix({colors[2]}, {colors[3]}, (t - {b}) / {1.0 - b});
}}
"""


RAMP_GLSL = _glsl_ramp()


def ramp(strength: np.ndarray) -> np.ndarray:
    """Same as ``ramp`` in the shaders: (...) in, (..., 3) out."""
    colors = np.array(_COLORS)
    return np.stack([np.interp(strength, _STOPS, colors[:, i]) for i in range(3)], axis=-1)
