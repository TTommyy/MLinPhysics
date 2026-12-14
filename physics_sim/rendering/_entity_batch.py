"""Draws every entity with one shader, so thousands cost only a few draw calls.

Everything is a quad: a ball, a rectangle, a box face, a shadow. The shader shapes
and textures it, which also lets it wrap the rotation pattern around a ball.
"""

import numpy as np
from kivy.graphics import Mesh, RenderContext
from kivy.graphics.texture import Texture

from physics_sim.textures import (
    DISC_FILL,
    MAP_SIZE,
    TILE_BORDER,
    EntityTextures,
    disc_map,
    tile_map,
)

# What the shader draws in a quad
DISC, TILE, SHADOW, SOLID = range(4)

# Cells of the texture that holds all maps, as (column, row)
BALL_CELL = (0, 0)
ROTATING_BALL_CELL = (1, 0)
CIRCLE_CELL = (0, 1)
TILE_CELL = (1, 1)

_VERTEX_DTYPE = np.dtype([
    ("position", np.float32, 2),
    ("local", np.float32, 2),  # -1..1 across the shape
    ("cell", np.float32, 2),
    ("tint", np.float32, 4),
    ("size", np.float32, 2),  # half width and height in pixels
    # Where the screen's right, up and towards-viewer axes point on the ball itself
    ("right", np.float32, 3),
    ("up", np.float32, 3),
    ("towards", np.float32, 3),
    ("kind", np.float32),
    ("patterned", np.float32),
    ("selected", np.float32),
    ("corner", np.float32),  # corner radius in pixels
])
_MESH_FORMAT = [
    (b"vPosition", 2, "float"),
    (b"vLocal", 2, "float"),
    (b"vCell", 2, "float"),
    (b"vTint", 4, "float"),
    (b"vSize", 2, "float"),
    (b"vRight", 3, "float"),
    (b"vUp", 3, "float"),
    (b"vTowards", 3, "float"),
    (b"vOptions", 4, "float"),
]
CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32)
_QUAD_INDICES = np.array([0, 1, 2, 2, 3, 0])
# Kivy meshes use 16-bit vertex indices
MAX_QUADS_PER_MESH = 65536 // 4

_VERTEX_SHADER = """
$HEADER$
attribute vec2 vLocal;
attribute vec2 vCell;
attribute vec4 vTint;
attribute vec2 vSize;
attribute vec3 vRight;
attribute vec3 vUp;
attribute vec3 vTowards;
attribute vec4 vOptions;
varying vec2 local;
varying vec2 cell;
varying vec4 tint;
varying vec2 size;
varying vec3 right;
varying vec3 up;
varying vec3 towards;
varying vec4 options;

void main() {
    local = vLocal;
    cell = vCell;
    tint = vTint;
    size = vSize;
    right = vRight;
    up = vUp;
    towards = vTowards;
    options = vOptions;
    gl_Position = projection_mat * modelview_mat * vec4(vPosition.xy, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """
$HEADER$
varying vec2 local;
varying vec2 cell;
varying vec4 tint;
varying vec2 size;
varying vec3 right;
varying vec3 up;
varying vec3 towards;
varying vec4 options;

const vec3 SELECTION = vec3(1.0, 0.85, 0.0);

vec4 read_map(vec2 point) {
    return texture2D(texture0, (cell + 0.5 + 0.5 * point) * 0.5);
}

// Alternating eighths of the ball, like a crash-test marker
vec3 add_pattern(vec3 color, float r) {
    float z = sqrt(max(0.0, 1.0 - r * r));
    vec3 body = local.x * right + local.y * up + z * towards;
    vec3 side = clamp(body * size.x, -1.0, 1.0);
    float marked = 0.5 + 0.5 * side.x * side.y * side.z;
    float brightness = dot(color, vec3(0.299, 0.587, 0.114));
    vec3 mark = brightness > 0.6 ? color * 0.35 : mix(color, vec3(1.0), 0.75);
    return mix(color, mark, marked);
}

vec4 shade(vec4 map, vec3 color, float coverage) {
    vec3 lit = mix(color * map.r, vec3(1.0), map.g);
    return vec4(lit, max(map.a, map.g) * coverage * tint.a);
}

vec4 disc() {
    float r = length(local);
    float coverage = clamp((1.0 - r) * size.x + 0.5, 0.0, 1.0);
    vec4 map = read_map(local / max(r, 1.0) * DISC_FILL);
    vec3 color = tint.rgb;
    if (options.y > 0.5) {
        color = add_pattern(color, r);
        map.a = max(map.a, 0.7);  // keeps the pattern readable on see-through balls
    }
    vec4 result = shade(map, color, coverage);
    if (options.z > 0.5) {
        // A ring just outside the ball, at least 2.5 pixels wide
        float width = max(0.14 * size.x, 2.5);
        float distance = (r - 1.0) * size.x - 0.5 * width;
        float ring = clamp(distance + 0.5, 0.0, 1.0) * clamp(width - distance + 0.5, 0.0, 1.0);
        result = mix(result, vec4(SELECTION, 1.0), ring);
    }
    return result;
}

vec4 tile() {
    vec2 from_edge = (1.0 - abs(local)) * size;
    vec2 border = vec2(min(16.0, min(size.x, size.y) * 0.67));
    // Keep the border's width fixed and stretch only the middle
    vec2 in_border = from_edge / border * TILE_BORDER;
    vec2 in_middle = TILE_BORDER
        + (from_edge - border) / max(size - border, 0.001) * (0.5 - TILE_BORDER);
    vec2 inset = mix(in_border, in_middle, step(border, from_edge));
    vec4 map = read_map(sign(local) * (1.0 - 2.0 * inset));

    vec2 past_corner = max(options.w - from_edge, 0.0);
    float coverage = options.w > 0.0
        ? clamp(options.w - length(past_corner) + 0.5, 0.0, 1.0) : 1.0;
    vec4 result = shade(map, tint.rgb, coverage);
    if (options.z > 0.5) {
        float edge = min(from_edge.x, from_edge.y);
        result = mix(result, vec4(SELECTION, coverage), clamp(3.5 - edge, 0.0, 1.0));
    }
    return result;
}

void main() {
    if (options.x < 0.5) {
        gl_FragColor = disc();
    } else if (options.x < 1.5) {
        gl_FragColor = tile();
    } else if (options.x < 2.5) {
        gl_FragColor = vec4(tint.rgb, tint.a * (1.0 - smoothstep(0.35, 1.0, length(local))));
    } else {
        gl_FragColor = tint;
    }
}
""".replace("DISC_FILL", str(DISC_FILL)).replace("TILE_BORDER", str(TILE_BORDER))


def new_quads(count: int, kind: int) -> np.ndarray:
    """``count`` quads of 4 vertices each, with ``kind`` and ``local`` filled in."""
    quads = np.zeros((count, 4), dtype=_VERTEX_DTYPE)
    quads["kind"] = kind
    quads["local"] = CORNERS
    return quads


def _build_atlas(textures: EntityTextures) -> Texture:
    maps = {
        BALL_CELL: disc_map(textures.ball, static=False),
        ROTATING_BALL_CELL: disc_map(textures.rotating_ball, static=False),
        CIRCLE_CELL: disc_map(textures.circle, static=True),
        TILE_CELL: tile_map(textures.rectangle),
    }
    side = 2 * MAP_SIZE
    pixels = np.empty((side, side, 4), dtype=np.uint8)
    for (column, row), values in maps.items():
        x, y = column * MAP_SIZE, row * MAP_SIZE
        pixels[y : y + MAP_SIZE, x : x + MAP_SIZE] = np.round(values * 255.0)
    # Smaller copies (mipmaps) keep small balls smooth
    atlas = Texture.create(size=(side, side), colorfmt="rgba", mipmap=True)
    atlas.min_filter = "linear_mipmap_linear"
    atlas.mag_filter = "linear"
    atlas.blit_buffer(pixels.tobytes(), colorfmt="rgba", bufferfmt="ubyte")
    return atlas


class EntityBatch:
    def __init__(self, textures: EntityTextures):
        self.instructions = RenderContext(
            vs=_VERTEX_SHADER,
            fs=_FRAGMENT_SHADER,
            use_parent_projection=True,
            use_parent_modelview=True,
        )
        self._atlas = _build_atlas(textures)
        self._meshes: list[Mesh] = []
        self._mesh_quads: list[int] = []

    def draw(self, quads: np.ndarray) -> None:
        """Show exactly these quads, later ones on top."""
        chunks = [
            quads[start : start + MAX_QUADS_PER_MESH]
            for start in range(0, len(quads), MAX_QUADS_PER_MESH)
        ]
        while len(self._meshes) > len(chunks):
            self.instructions.remove(self._meshes.pop())
            self._mesh_quads.pop()
        while len(self._meshes) < len(chunks):
            mesh = Mesh(fmt=_MESH_FORMAT, mode="triangles", texture=self._atlas)
            self.instructions.add(mesh)
            self._meshes.append(mesh)
            self._mesh_quads.append(0)
        for i, (mesh, chunk) in enumerate(zip(self._meshes, chunks)):
            mesh.vertices = np.ascontiguousarray(chunk).view(np.float32).ravel()
            if self._mesh_quads[i] != len(chunk):
                first_vertices = 4 * np.arange(len(chunk))[:, None]
                mesh.indices = (first_vertices + _QUAD_INDICES).astype(np.uint16).ravel()
                self._mesh_quads[i] = len(chunk)
