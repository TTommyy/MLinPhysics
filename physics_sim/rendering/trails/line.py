from .base import ShaderTrails


class LineTrails(ShaderTrails):
    """The whole path."""

    @classmethod
    def get_name(cls) -> str:
        return "line"

    @classmethod
    def get_style_shader(cls) -> str:
        return """
float piece_opacity(float step, float age) {
    return 1.0;
}
"""
