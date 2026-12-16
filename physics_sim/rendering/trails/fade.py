from .base import ShaderTrails


class FadeTrails(ShaderTrails):
    """The last seconds of the path, fainter with age."""

    @classmethod
    def get_name(cls) -> str:
        return "fade"

    @classmethod
    def get_style_shader(cls) -> str:
        return """
float piece_opacity(float step, float age) {
    return 1.0 - age / fade_steps;
}
"""
