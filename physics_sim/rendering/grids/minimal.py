from .shader_grid import ShaderGrid


class MinimalGrid(ShaderGrid):
    """A few thin lines."""

    @classmethod
    def get_name(cls) -> str:
        return "minimal"

    @classmethod
    def get_pattern_shader(cls) -> str:
        return """
void paint_grid(inout vec4 color, float strength) {
    paint(color, strength * 0.10 * lines(spacing, 1.0));
    paint(color, strength * 0.16 * lines(2.0 * spacing, 1.0));
}
"""
