from .base import ShaderTrails


class DotTrails(ShaderTrails):
    """A dot every few steps, so faster balls have them farther apart."""

    @classmethod
    def get_name(cls) -> str:
        return "dots"

    @classmethod
    def draws_dots(cls) -> bool:
        return True

    @classmethod
    def get_style_shader(cls) -> str:
        return """
float piece_opacity(float step, float age) {
    // Half a step more, so that rounding can't turn 0 into almost dot_steps
    return mod(step + 0.5, dot_steps) < 1.0 ? 1.0 : 0.0;
}
"""
