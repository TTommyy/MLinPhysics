from .shader_grid import ShaderGrid


class DotGrid(ShaderGrid):
    """Dots where lines would cross, larger at every second one."""

    @classmethod
    def get_name(cls) -> str:
        return "dots"

    @classmethod
    def get_pattern_shader(cls) -> str:
        return """
float dots() {
    vec2 at = place / spacing;
    vec2 per_pixel = fwidth(at);
    vec2 offset = (fract(at - 0.5) - 0.5) / per_pixel;
    vec2 from_major = 2.0 * abs(fract(0.5 * at - 0.5) - 0.5);
    float major = step(max(from_major.x, from_major.y), 0.5);
    float covered = clamp(mix(1.1, 1.9, major) - length(offset) + 0.5, 0.0, 1.0);
    float fade = clamp(1.4 - 5.0 * max(per_pixel.x, per_pixel.y), 0.0, 1.0);
    return covered * mix(0.45, 0.70, major) * fade;
}

void paint_grid(inout vec4 color, float strength) {
    paint(color, strength * dots());
}
"""
