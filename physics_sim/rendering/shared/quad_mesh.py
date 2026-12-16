"""Many quads drawn with one shader in as few draw calls as possible."""

import numpy as np
from kivy.graphics import Mesh, RenderContext
from kivy.graphics.texture import Texture

CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32)
_QUAD_INDICES = np.array([0, 1, 2, 2, 3, 0])
# Kivy meshes use 16-bit vertex indices
MAX_QUADS_PER_MESH = 65536 // 4


class QuadMesh:
    """``fields`` are the vertex data as (name, number of floats).

    Quads are arrays of shape (count, 4 corners) with these fields. The shader gets
    the field "position" as the attribute "vPosition", and so on.
    """

    def __init__(
        self,
        fields: list[tuple[str, int]],
        vertex_shader: str,
        fragment_shader: str,
        texture: Texture | None = None,
    ):
        self.dtype = np.dtype([(name, np.float32, (size,)) for name, size in fields])
        self.instructions = RenderContext(
            vs=vertex_shader,
            fs=fragment_shader,
            use_parent_projection=True,
            use_parent_modelview=True,
        )
        self._format = [
            (f"v{name[0].upper()}{name[1:]}".encode(), size, "float") for name, size in fields
        ]
        self._texture = texture
        self._meshes: list[Mesh] = []
        self._mesh_quads: list[int] = []

    def new_quads(self, count: int) -> np.ndarray:
        return np.zeros((count, 4), dtype=self.dtype)

    def set_uniforms(self, **values) -> None:
        for name, value in values.items():
            self.instructions[name] = (
                float(value) if np.ndim(value) == 0 else tuple(float(v) for v in value)
            )

    def set_texture(self, texture: Texture) -> None:
        self._texture = texture
        for mesh in self._meshes:
            mesh.texture = texture

    def clear(self) -> None:
        self.draw(self.new_quads(0))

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
            mesh = Mesh(fmt=self._format, mode="triangles", texture=self._texture)
            self.instructions.add(mesh)
            self._meshes.append(mesh)
            self._mesh_quads.append(0)
        for i, (mesh, chunk) in enumerate(zip(self._meshes, chunks)):
            mesh.vertices = np.ascontiguousarray(chunk).view(np.float32).ravel()
            if self._mesh_quads[i] != len(chunk):
                first_vertices = 4 * np.arange(len(chunk))[:, None]
                mesh.indices = (first_vertices + _QUAD_INDICES).astype(np.uint16).ravel()
                self._mesh_quads[i] = len(chunk)
