"""Force strength in 3D as nested glass shells filling the simulation box.

The field is sampled on a grid and stored in a texture. For every pixel, the shader
follows the line of sight through the box and adds up thin fog, which is denser where
the force is stronger, and a glass shell at each level of strength.
"""

import numpy as np
from kivy.graphics.texture import Texture
from numba import njit

from physics_sim.core import Camera, ForceField, Viewport
from physics_sim.rendering.shared.quad_mesh import CORNERS, QuadMesh
from physics_sim.rendering.shared.strength_colors import RAMP_GLSL, ramp

# Field samples along x, y and z. The slices along z are tiled in one texture.
SAMPLES = (40, 28, 24)
TILES = (6, 4)
# Strength stored as the texture's brightest value. Above 1 so that the shell at 1,
# the strongest level that's drawn, doesn't sit on a cut-off edge.
MAX_STRENGTH = 1.5

# Shells are drawn where the strength is just below 2/6, 3/6, ... 6/6. Not exactly
# there, because a field that is the same everywhere has a strength of exactly 1, and
# rounding errors would then look like crossing that shell again and again.
LEVELS = 6
FIRST_LEVEL = 2
LEVEL_OFFSET = 0.03
FOG_THIN, FOG_DENSE = 0.06, 0.65
SHELL_OPACITY = 0.07

_FIELDS = [("position", 2), ("sight", 2)]
_VERTEX_SHADER = """
$HEADER$
attribute vec2 vSight;
varying vec2 sight;

void main() {
    sight = vSight;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""
_FRAGMENT_SHADER = """
$HEADER$
varying vec2 sight;
uniform vec3 camera_right;
uniform vec3 camera_up;
uniform vec3 camera_forward;
uniform float camera_distance;
uniform vec3 box;
uniform vec3 light;
""" + RAMP_GLSL + """
const int STEPS = 56;
const vec3 SAMPLES = vec3(@NX@, @NY@, @NZ@);
const vec2 TILES = vec2(@TX@, @TY@);

// Where to read a slice of the field. The lower half of the texture has strengths,
// the upper half has the directions in which the strength grows.
vec2 slice_position(vec3 point, float slice, float part) {
    vec2 tile = vec2(mod(slice, TILES.x), floor(slice / TILES.x) + part * TILES.y);
    vec2 inside = clamp(point.xy * SAMPLES.xy, vec2(0.5), SAMPLES.xy - 0.5);
    return (tile * SAMPLES.xy + inside) / (vec2(1.0, 2.0) * TILES * SAMPLES.xy);
}

float strength_at(vec3 point) {
    float z = clamp(point.z * SAMPLES.z - 0.5, 0.0, SAMPLES.z - 1.001);
    float slice = floor(z);
    // Each slice also has the next one in its green channel
    vec2 pair = texture2D(texture0, slice_position(point, slice, 0.0)).rg;
    return mix(pair.r, pair.g, z - slice) * @MAX_STRENGTH@;
}

vec3 normal_at(vec3 point) {
    float z = clamp(point.z * SAMPLES.z - 0.5, 0.0, SAMPLES.z - 1.001);
    float slice = floor(z);
    vec3 here = texture2D(texture0, slice_position(point, slice, 1.0)).rgb;
    vec3 next = texture2D(texture0, slice_position(point, slice + 1.0, 1.0)).rgb;
    return normalize(mix(here, next, z - slice) * 2.0 - 1.0 + 1e-4);
}

void main() {
    // The line of sight is origin + s * direction, where s is the depth
    vec3 off_axis = sight.x * camera_right + sight.y * camera_up;
    vec3 origin = 0.5 * box + off_axis;
    vec3 direction = camera_forward + off_axis / camera_distance;
    vec3 to_low = -origin / direction;
    vec3 to_high = (box - origin) / direction;
    vec3 nearer = min(to_low, to_high);
    vec3 farther = max(to_low, to_high);
    float enter = max(max(nearer.x, nearer.y), nearer.z);
    float leave = min(min(farther.x, farther.y), farther.z);
    if (leave <= enter) discard;

    float step_size = (leave - enter) / float(STEPS);
    float step_length = length(direction) * step_size / length(box);
    vec3 view = normalize(direction);
    // Starting each pixel at a slightly different depth hides the steps
    float offset = fract(
        52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))
    );

    vec4 total = vec4(0.0);
    float previous = strength_at((origin + direction * enter) / box);
    for (int i = 0; i < STEPS; i++) {
        float s = enter + step_size * (float(i) + offset);
        float strength = strength_at((origin + direction * s) / box);
        float shown = min(strength, 1.0);

        float fog = 1.0 - exp(-step_length * (@FOG_THIN@ + @FOG_DENSE@ * shown * shown));
        total += vec4(mix(vec3(1.0), ramp(0.8 * shown), 0.75) * fog, fog) * (1.0 - total.a);

        float low = floor((previous + @LEVEL_OFFSET@) * @LEVELS@);
        float high = floor((strength + @LEVEL_OFFSET@) * @LEVELS@);
        float level = max(low, high);
        if (low != high && level >= @FIRST_LEVEL@ && level <= @LEVELS@) {
            level = level / @LEVELS@ - @LEVEL_OFFSET@;
            float part = clamp((level - previous) / (strength - previous + 1e-5), 0.0, 1.0);
            vec3 normal = normal_at((origin + direction * (s - step_size * (1.0 - part))) / box);
            if (dot(normal, view) > 0.0) normal = -normal;
            // Glass is clearer face on and reflects more at its rims
            float rim = pow(1.0 - abs(dot(normal, view)), 3.0);
            float highlight = 0.55 * pow(max(dot(reflect(view, normal), light), 0.0), 50.0);
            float opacity = @SHELL_OPACITY@ + 0.60 * rim;
            vec3 color = mix(ramp(0.9 * level), vec3(1.0), 0.18 * rim);
            total += vec4(color * opacity + highlight, min(opacity + highlight, 1.0))
                * (1.0 - total.a);
        }
        previous = strength;
        if (total.a > 0.97) break;
    }
    gl_FragColor = vec4(total.rgb / max(total.a, 1e-4), total.a);
}
"""
for _name, _value in {
    "NX": float(SAMPLES[0]), "NY": float(SAMPLES[1]), "NZ": float(SAMPLES[2]),
    "TX": float(TILES[0]), "TY": float(TILES[1]),
    "MAX_STRENGTH": MAX_STRENGTH,
    "LEVELS": float(LEVELS), "LEVEL_OFFSET": LEVEL_OFFSET, "FIRST_LEVEL": float(FIRST_LEVEL),
    "FOG_THIN": FOG_THIN, "FOG_DENSE": FOG_DENSE, "SHELL_OPACITY": SHELL_OPACITY,
}.items():  # fmt: skip
    _FRAGMENT_SHADER = _FRAGMENT_SHADER.replace(f"@{_name}@", str(_value))


def _axes(camera: Camera) -> np.ndarray:
    return np.stack([camera.right, camera.up, camera.forward])


class GlassVolume:
    def __init__(self):
        nx, ny, _ = SAMPLES
        self._texture = Texture.create(
            size=(TILES[0] * nx, 2 * TILES[1] * ny), colorfmt="rgba"
        )
        self._texture.min_filter = self._texture.mag_filter = "linear"
        self._mesh = QuadMesh(_FIELDS, _VERTEX_SHADER, _FRAGMENT_SHADER, self._texture)
        self.instructions = self._mesh.instructions
        self._strengths: np.ndarray | None = None

    def clear(self) -> None:
        self._mesh.clear()
        self._strengths = None

    def update(self, viewport: Viewport, field: ForceField) -> None:
        box = viewport.bounds
        axes = [(np.arange(n) + 0.5) * size / n for n, size in zip(SAMPLES, box)]
        z, y, x = np.meshgrid(*axes[::-1], indexing="ij")
        points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        magnitudes = np.linalg.norm(field.vectors(points), axis=1).reshape(SAMPLES[::-1])
        strengths = field.strength(magnitudes)
        self._strengths = np.minimum(strengths, MAX_STRENGTH)
        self._fill_texture(strengths, box)

        self._box = box
        self._camera = viewport.camera
        # From the upper left and towards the viewer, like the light on the balls
        light = np.array([-0.45, 0.62, -0.64]) @ _axes(viewport.camera)
        self._mesh.set_uniforms(
            camera_right=viewport.camera.right,
            camera_up=viewport.camera.up,
            camera_forward=viewport.camera.forward,
            camera_distance=viewport.camera.distance,
            box=box,
            light=light / np.linalg.norm(light),
        )
        left, right, bottom, top = viewport.box_on_screen
        middle = np.array([left + right, bottom + top]) / 2.0
        half = np.array([right - left, top - bottom]) / 2.0
        quad = self._mesh.new_quads(1)
        quad["position"] = middle + CORNERS * half
        screen_center = (viewport.region.center_x, viewport.region.center_y)
        quad["sight"] = (quad["position"] - screen_center) / viewport.pixels_per_unit
        self._mesh.draw(quad)

    def _fill_texture(self, strengths: np.ndarray, box: np.ndarray) -> None:
        nx, ny, _ = SAMPLES
        columns, rows = TILES

        def tiled(volume: np.ndarray) -> np.ndarray:
            slices = volume.reshape(rows, columns, ny, nx)
            return slices.transpose(0, 2, 1, 3).reshape(rows * ny, columns * nx)

        # The logarithm keeps directions accurate where the strength changes abruptly
        spacings = [size / n for size, n in zip(box, SAMPLES)]
        growth = np.gradient(np.log(strengths + 0.05), *spacings[::-1])[::-1]
        length = np.maximum(np.sqrt(sum(part**2 for part in growth)), 1e-6)

        pixels = np.zeros((2 * rows * ny, columns * nx, 4), dtype=np.uint8)
        stored = np.round(self._strengths / MAX_STRENGTH * 255.0)
        pixels[: rows * ny, :, 0] = tiled(stored)
        pixels[: rows * ny, :, 1] = tiled(np.concatenate([stored[1:], stored[-1:]]))
        for channel, part in enumerate(growth):
            pixels[rows * ny :, :, channel] = tiled(np.round((part / length + 1.0) * 127.5))
        self._texture.blit_buffer(pixels.tobytes(), colorfmt="rgba", bufferfmt="ubyte")

    def tint_at(self, points: np.ndarray) -> np.ndarray | None:
        """Color and opacity of the glass between the viewer and each point, (n, 4)."""
        if self._strengths is None:
            return None
        return _glass_over(
            points,
            self._strengths,
            self._box,
            _axes(self._camera),
            self._camera.distance,
            _RAMP,
        )


_RAMP = ramp(np.linspace(0.0, 1.0, 65))


@njit(cache=True)
def _strength_at(strengths: np.ndarray, x: float, y: float, z: float) -> float:
    """Strength at a point given as 0..1 along each side of the box."""
    nz, ny, nx = strengths.shape
    x = min(max(x * nx - 0.5, 0.0), nx - 1.001)
    y = min(max(y * ny - 0.5, 0.0), ny - 1.001)
    z = min(max(z * nz - 0.5, 0.0), nz - 1.001)
    i, j, k = int(x), int(y), int(z)
    fx, fy, fz = x - i, y - j, z - k
    total = 0.0
    for dk in range(2):
        wz = fz if dk else 1.0 - fz
        for dj in range(2):
            wy = fy if dj else 1.0 - fy
            row = strengths[k + dk, j + dj]
            total += wz * wy * (row[i] * (1.0 - fx) + row[i + 1] * fx)
    return total


@njit(cache=True)
def _glass_over(
    points: np.ndarray,
    strengths: np.ndarray,
    box: np.ndarray,
    camera: np.ndarray,
    camera_distance: float,
    ramp_colors: np.ndarray,
) -> np.ndarray:
    """The shader's loop, stopped at each point and without rims and highlights."""
    steps = 24
    diagonal = np.sqrt(np.sum(box**2))
    last_color = len(ramp_colors) - 1
    glass = np.zeros((len(points), 4))
    direction = np.empty(3)
    for n in range(len(points)):
        relative = points[n] - 0.5 * box
        depth = np.sum(relative * camera[2])
        perspective = camera_distance / (camera_distance + depth)
        sight_x = np.sum(relative * camera[0]) * perspective
        sight_y = np.sum(relative * camera[1]) * perspective
        enter = -1e30
        for axis in range(3):
            off_axis = sight_x * camera[0, axis] + sight_y * camera[1, axis]
            direction[axis] = camera[2, axis] + off_axis / camera_distance
            if abs(direction[axis]) > 1e-12:
                origin = 0.5 * box[axis] + off_axis
                a = -origin / direction[axis]
                b = (box[axis] - origin) / direction[axis]
                enter = max(enter, min(a, b))
        if depth <= enter:
            continue

        step_size = (depth - enter) / steps
        step_length = np.sqrt(np.sum(direction**2)) * step_size / diagonal
        clear = 1.0
        previous = -1.0
        for i in range(steps + 1):
            at = (points[n] + direction * (enter + i * step_size - depth)) / box
            strength = _strength_at(strengths, at[0], at[1], at[2])
            shown = min(strength, 1.0)
            if i > 0:
                opacity = 1.0 - np.exp(-step_length * (FOG_THIN + FOG_DENSE * shown * shown))
                color = ramp_colors[int(0.8 * shown * last_color)]
                for c in range(3):
                    glass[n, c] += clear * opacity * (0.25 + 0.75 * color[c])
                clear *= 1.0 - opacity

                low = int((previous + LEVEL_OFFSET) * LEVELS)
                high = int((strength + LEVEL_OFFSET) * LEVELS)
                level = max(low, high)
                if low != high and FIRST_LEVEL <= level <= LEVELS:
                    opacity = SHELL_OPACITY + 0.08  # with an average rim
                    color = ramp_colors[int(0.9 * level / LEVELS * last_color)]
                    for c in range(3):
                        glass[n, c] += clear * opacity * color[c]
                    clear *= 1.0 - opacity
            previous = strength
        glass[n, 3] = 1.0 - clear
        for c in range(3):
            glass[n, c] /= max(glass[n, 3], 1e-9)
    return glass
