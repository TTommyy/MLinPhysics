from functools import lru_cache

import numpy as np

from physics_sim.core import EntityRenderer, TintAt, Viewport
from physics_sim.rendering.layers import Layers
from physics_sim.rendering.shared.quad_mesh import CORNERS
from physics_sim.textures import EntityTextures
from physics_sim.ui.utils import color_to_rgba

from .entity_mesh import (
    BALL_CELL,
    CIRCLE_CELL,
    DISC,
    ROTATING_BALL_CELL,
    SHADOW,
    SOLID,
    TILE,
    TILE_CELL,
    EntityMesh,
    new_quads,
)

_DISC_TYPES = {"circle", "circle_static", "sphere", "sphere_static"}
_TILE_TYPES = {"rectangle", "box"}

_SHADOW_TINT = (0.12, 0.13, 0.18, 0.34)
_SHADOW_STEM_TINT = (0.35, 0.37, 0.42, 0.25)

_BOX_CORNERS = np.array([
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
])  # fmt: skip
# Corners go around each face, starting so that side faces are drawn upright
_BOX_FACES = np.array([
    (4, 5, 6, 7),  # +Z top
    (3, 2, 1, 0),  # -Z bottom
    (1, 2, 6, 5),  # +X right
    (3, 0, 4, 7),  # -X left
    (2, 3, 7, 6),  # +Y back
    (0, 1, 5, 4),  # -Y front
])
_BOX_NORMALS = np.array(
    [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
)
_BOX_SHADES = np.array([1.12, 0.65, 0.95, 0.78, 0.86, 0.92])


@lru_cache(maxsize=4096)
def _rgba(color: tuple | None) -> tuple[float, float, float, float]:
    return color_to_rgba(color)


def _tints(entities: list[dict]) -> np.ndarray:
    colors = [data.get("color") for data in entities]
    # Colors may be lists, which can't be cached and can change in place
    return np.array([_rgba(c if c is None else tuple(c)) for c in colors])


def _positions_2d(entities: list[dict]) -> np.ndarray:
    return np.array([data["position"][:2] for data in entities], dtype=np.float64)


def _position_3d(position) -> tuple[float, float, float]:
    return (position[0], position[1], position[2] if len(position) >= 3 else 0.0)


def _rotation_vector(orientation) -> tuple[float, float, float]:
    if isinstance(orientation, (list, tuple, np.ndarray)) and len(orientation) == 3:
        return tuple(orientation)
    return (0.0, 0.0, float(orientation))


def _rotation_matrices(rot_vecs: np.ndarray) -> np.ndarray:
    """Rodrigues' formula for many rotation vectors: (n, 3) in, (n, 3, 3) out."""
    angles = np.linalg.norm(rot_vecs, axis=1)
    # Dividing by 1 for a zero rotation leaves a zero axis, which means no rotation
    x, y, z = (rot_vecs / np.where(angles > 0.0, angles, 1.0)[:, None]).T
    zero = np.zeros_like(x)
    cross = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    sin_a = np.sin(angles)[:, None, None]
    cos_a = np.cos(angles)[:, None, None]
    return np.eye(3) + sin_a * cross + (1.0 - cos_a) * (cross @ cross)


class _Shapes:
    """Entities split by how they are drawn, with each one's row in the original order."""

    def __init__(self, entities: list[dict], selected_ids: set[str]):
        self.discs: list[dict] = []
        self.tiles: list[dict] = []
        self.disc_rows: list[int] = []
        self.tile_rows: list[int] = []
        for data in entities:
            row = len(self.discs) + len(self.tiles)
            if data["render_type"] in _DISC_TYPES:
                self.discs.append(data)
                self.disc_rows.append(row)
            elif data["render_type"] in _TILE_TYPES:
                self.tiles.append(data)
                self.tile_rows.append(row)
        self.disc_selected = [data["id"] in selected_ids for data in self.discs]
        self.tile_selected = [data["id"] in selected_ids for data in self.tiles]


class TexturedEntities(EntityRenderer):
    """Balls and obstacles with a texture, and shadows on the floor in 3D."""

    @classmethod
    def get_name(cls) -> str:
        return "textured"

    def __init__(self, layers: Layers, textures: EntityTextures):
        self._mesh = EntityMesh(textures)
        layers.entities.add(self._mesh.instructions)

    def set_textures(self, textures: EntityTextures) -> None:
        self._mesh.set_textures(textures)

    def clear(self) -> None:
        self._mesh.draw(new_quads(0, DISC))

    def render(
        self,
        viewport: Viewport,
        entities: list[dict],
        selected_ids: set[str],
        tint_at: TintAt,
    ) -> None:
        shapes = _Shapes(entities, selected_ids)
        if viewport.dimensions == 3:
            self._mesh.draw(self._quads_3d(viewport, shapes, tint_at))
        else:
            self._mesh.draw(self._quads_2d(viewport, shapes))

    def _disc_quads(
        self, shapes: _Shapes, centers: np.ndarray, radii: np.ndarray, view: np.ndarray
    ) -> np.ndarray:
        """Quads for balls and circles at screen ``centers``, with ``radii`` in pixels.

        The columns of ``view`` are the screen's right, up and towards-viewer axes.
        """
        discs = shapes.discs
        quads = new_quads(len(discs), DISC)
        static = np.array([
            data.get("render_type") in ("circle_static", "sphere_static") for data in discs
        ])
        rotating = np.array([bool(data.get("enable_rotation")) for data in discs])
        selected = np.array(shapes.disc_selected)

        # Room for a smooth edge and, around selected balls, the selection ring
        ring = np.where(selected, 1.5 * np.maximum(0.14 * radii, 2.5), 0.0)
        extent = (radii + ring + 1.0) / radii
        quads["local"] = CORNERS * extent[:, None, None]
        quads["position"] = centers[:, None, :] + quads["local"] * radii[:, None, None]
        quads["size"] = radii[:, None, None]
        quads["tint"] = _tints(discs)[:, None]
        cells = np.where(rotating[:, None], ROTATING_BALL_CELL, BALL_CELL)
        quads["cell"] = np.where(static[:, None], CIRCLE_CELL, cells)[:, None]
        quads["selected"] = selected[:, None]

        rows = np.flatnonzero(rotating)
        if len(rows):
            rot_vecs = np.array(
                [_rotation_vector(discs[i].get("orientation", 0.0)) for i in rows],
                dtype=np.float64,
            )
            # Rotating back from the world to the ball is the transposed matrix
            on_ball = _rotation_matrices(rot_vecs).transpose(0, 2, 1) @ view
            quads["right"][rows] = on_ball[:, None, :, 0]
            quads["up"][rows] = on_ball[:, None, :, 1]
            quads["towards"][rows] = on_ball[:, None, :, 2]
            quads["patterned"][rows] = 1.0
        return quads

    # ------------------------------------------------------------------ 2D
    def _quads_2d(self, viewport: Viewport, shapes: _Shapes) -> np.ndarray:
        discs, tiles = shapes.discs, shapes.tiles
        quads = new_quads(len(discs) + len(tiles), DISC)
        if discs:
            radii = np.array([float(data["radius"]) for data in discs]) * viewport.pixels_per_unit
            centers = viewport.to_screen(_positions_2d(discs))
            quads[shapes.disc_rows] = self._disc_quads(
                shapes, centers, np.maximum(radii, 0.5), np.eye(3)
            )
        if tiles:
            sizes = np.array([(float(d["width"]), float(d["height"])) for d in tiles])
            half = np.maximum(sizes * viewport.pixels_per_unit, 1.0) / 2.0
            corners = viewport.to_screen(_positions_2d(tiles))[:, None] + CORNERS * half[:, None]
            rects = self._tile_quads(corners, half, _tints(tiles), shapes.tile_selected)
            rects["corner"] = np.minimum(8.0, half.min(axis=1) / 3.0)[:, None]
            quads[shapes.tile_rows] = rects
        return quads

    @staticmethod
    def _tile_quads(
        corners: np.ndarray, half_sizes: np.ndarray, tints: np.ndarray, selected
    ) -> np.ndarray:
        quads = new_quads(len(corners), TILE)
        quads["position"] = corners
        quads["size"] = half_sizes[:, None]
        quads["tint"] = tints[:, None]
        quads["cell"] = TILE_CELL
        quads["selected"] = np.asarray(selected)[:, None]
        return quads

    # ------------------------------------------------------------------ 3D
    def _quads_3d(
        self, viewport: Viewport, shapes: _Shapes, tint_at: TintAt
    ) -> np.ndarray:
        discs, tiles = shapes.discs, shapes.tiles
        count = len(discs) + len(tiles)
        if count == 0:
            return new_quads(0, DISC)
        depths = np.empty(count)
        shadows = []
        bodies = []
        rows = []
        if discs:
            centers = np.array([_position_3d(data["position"]) for data in discs])
            radii = np.array([float(data["radius"]) for data in discs])
            projected = viewport.project(centers)
            depths[shapes.disc_rows] = projected[:, 2]
            radii_px = np.maximum(1.5, radii * viewport.pixels_per_unit * projected[:, 3])
            view = np.column_stack([viewport.camera.right, viewport.camera.up, viewport.camera.towards_viewer])
            shadows = self._shadow_quads(viewport, centers, radii, projected[:, :2])
            balls = self._disc_quads(shapes, projected[:, :2], radii_px, view)
            self._cover(balls, centers, tint_at)
            bodies.append(balls)
            rows.append(np.array(shapes.disc_rows))
        if tiles:
            centers = np.array([_position_3d(data["position"]) for data in tiles])
            depths[shapes.tile_rows] = viewport.project(centers)[:, 2]
            faces, face_count = self._box_quads(viewport, shapes, centers)
            self._cover(faces, np.repeat(centers, face_count, axis=0), tint_at)
            bodies.append(faces)
            rows.append(np.repeat(shapes.tile_rows, face_count))

        # Draw back to front. A box's faces never overlap, so their order is free.
        rank = np.empty(count, dtype=np.int64)
        rank[np.argsort(-depths, kind="stable")] = np.arange(count)
        order = np.argsort(rank[np.concatenate(rows)], kind="stable")
        # Shadows come first so they always lie on the z=0 floor
        return np.concatenate([*shadows, np.concatenate(bodies)[order]])

    @staticmethod
    def _cover(quads: np.ndarray, centers: np.ndarray, tint_at: TintAt) -> None:
        """Tint shapes by what is drawn in front of them."""
        tint = tint_at(centers)
        if tint is not None:
            quads["cover"] = tint[:, None]

    def _shadow_quads(
        self, viewport: Viewport, centers: np.ndarray, radii: np.ndarray, on_screen: np.ndarray
    ) -> list[np.ndarray]:
        """Floor shadows of the spheres in the air, and the lines up to the spheres."""
        in_air = centers[:, 2] > radii * 0.2
        floor = viewport.project(centers[in_air] * (1.0, 1.0, 0.0))
        sizes = np.maximum(1.0, radii[in_air] * viewport.pixels_per_unit * floor[:, 3] * 0.85)
        # A soft shadow fades towards its edge, so it needs to be larger
        half = sizes[:, None] * 1.3 * (1.0, 0.55)
        shadows = new_quads(len(floor), SHADOW)
        shadows["position"] = floor[:, None, :2] + CORNERS * half[:, None]
        shadows["tint"] = _SHADOW_TINT

        start, end = floor[:, :2], on_screen[in_air]
        along = end - start
        length = np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)[:, None]
        side = 0.5 * np.column_stack([-along[:, 1], along[:, 0]]) / length
        stems = new_quads(len(floor), SOLID)
        stems["position"] = np.stack(
            [start - side, start + side, end + side, end - side], axis=1
        )
        stems["tint"] = _SHADOW_STEM_TINT
        return [shadows, stems]

    def _box_quads(
        self, viewport: Viewport, shapes: _Shapes, centers: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Quads of the faces the camera can see, and how many that is per box."""
        boxes = shapes.tiles
        visible = np.flatnonzero(_BOX_NORMALS @ viewport.camera.towards_viewer > 0.0)
        half = 0.5 * np.array([
            (float(d["width"]), float(d["height"]), float(d.get("depth", d["height"])))
            for d in boxes
        ])
        corners = viewport.project(centers[:, None] + _BOX_CORNERS * half[:, None])
        faces = corners[:, _BOX_FACES[visible], :2].reshape(-1, 4, 2)

        tints = np.repeat(_tints(boxes)[:, None], len(visible), axis=1)
        tints[..., :3] = np.minimum(1.0, tints[..., :3] * _BOX_SHADES[visible][:, None])
        # Half the average length of the two opposite sides, so edges look even
        sides = np.linalg.norm(np.roll(faces, -1, axis=1) - faces, axis=2)
        half_sizes = np.maximum((sides[:, :2] + sides[:, 2:]) / 4.0, 0.5)
        selected = np.repeat(shapes.tile_selected, len(visible))
        quads = self._tile_quads(faces, half_sizes, tints.reshape(-1, 4), selected)
        return quads, len(visible)
