from .shader_grid import ShaderGrid


class RuledGrid(ShaderGrid):
    """Fine, medium and strong lines, like engineering paper."""

    @classmethod
    def get_name(cls) -> str:
        return "ruled"

    @classmethod
    def get_pattern_shader(cls) -> str:
        return """
void paint_grid(inout vec4 color, float strength) {
    paint(color, strength * 0.09 * lines(0.5 * spacing, 1.0));
    paint(color, strength * 0.17 * lines(spacing, 1.0));
    paint(color, strength * 0.24 * lines(2.0 * spacing, 1.5));
}
"""
