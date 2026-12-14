import math
from dataclasses import dataclass

import numpy as np

from .layout_region import LayoutRegion
from .validation import validate_bounds

_MAX_ELEVATION = math.radians(82.0)
_ZOOM_LIMITS = (0.35, 3.5)
# Part of the region, on each side of its center, that the box may fill in 3D
_FILL_3D = 0.43


@dataclass(frozen=True)
class Camera:
    """The 3D camera: perpendicular unit vectors, and its distance to the box center."""

    right: np.ndarray
    up: np.ndarray
    towards_viewer: np.ndarray
    distance: float

    @property
    def forward(self) -> np.ndarray:
        return -self.towards_viewer


class Viewport:
    """Where the simulation is on screen, in 2D and 3D. World +Z is up in 3D.

    Points are arrays whose last axis has the 2 or 3 coordinates, so every method that
    takes points takes one or many.
    """

    def __init__(self, region: LayoutRegion, bounds: tuple[float, ...]):
        self.azimuth = math.radians(-62.0)
        self.elevation = math.radians(24.0)
        self.zoom = 1.0
        self.revision = 0  # changes whenever anything moves on screen
        self.region = region
        self._set_bounds(bounds)
        self._update()

    def _set_bounds(self, bounds: tuple[float, ...]) -> None:
        self.bounds = np.array(validate_bounds(bounds), dtype=np.float64)
        self.dimensions = len(self.bounds)

    # ------------------------------------------------------------------ changes
    def set_region(self, x: float, y: float, width: float, height: float) -> None:
        self.region = LayoutRegion(int(x), int(y), int(width), int(height))
        self._update()

    def set_bounds(self, bounds: tuple[float, ...]) -> None:
        """Change the size of the simulation, and with 2 or 3 bounds its dimensions."""
        self._set_bounds(bounds)
        self._update()

    def orbit(self, azimuth: float, elevation: float) -> None:
        """Turn the camera around the box, by angles in radians."""
        self.azimuth += float(azimuth)
        turned = self.elevation + float(elevation)
        self.elevation = max(-_MAX_ELEVATION, min(_MAX_ELEVATION, turned))
        self._update()

    def zoom_by(self, factor: float) -> None:
        low, high = _ZOOM_LIMITS
        self.zoom = max(low, min(high, self.zoom * float(factor)))
        self._update()

    def _update(self) -> None:
        self.revision += 1
        if self.dimensions == 2:
            self._update_2d()
        else:
            self._update_3d()

    def _update_2d(self) -> None:
        width, height = self.bounds
        size = (self.region.width, self.region.height)
        self.pixels_per_unit = (
            1.0 if self.is_empty else float(min(size[0] / width, size[1] / height))
        )
        self._origin = (
            self.region.left + max(0.0, (size[0] - width * self.pixels_per_unit) / 2),
            self.region.bottom + max(0.0, (size[1] - height * self.pixels_per_unit) / 2),
        )

    def _update_3d(self) -> None:
        cos_el, sin_el = math.cos(self.elevation), math.sin(self.elevation)
        cos_az, sin_az = math.cos(self.azimuth), math.sin(self.azimuth)
        self.camera = Camera(
            right=np.array([-sin_az, cos_az, 0.0]),
            up=np.array([-sin_el * cos_az, -sin_el * sin_az, cos_el]),
            towards_viewer=np.array([cos_el * cos_az, cos_el * sin_az, sin_el]),
            distance=max(1.5 * float(np.linalg.norm(self.bounds)), 1.0),
        )
        self.pixels_per_unit = 1.0
        self.box_on_screen = (0.0, 0.0, 0.0, 0.0)
        if self.is_empty:
            return

        corners = np.stack(np.meshgrid(*[(0.0, b) for b in self.bounds]), axis=-1)
        corners = corners.reshape(-1, 3)
        # How far the box reaches from the center of the screen at 1 pixel per unit
        x, y = self.project(corners)[:, :2].T
        reach_x = max(1e-6, float(np.abs(x - self.region.center_x).max()))
        reach_y = max(1e-6, float(np.abs(y - self.region.center_y).max()))
        fitting = min(
            _FILL_3D * self.region.width / reach_x, _FILL_3D * self.region.height / reach_y
        )
        self.pixels_per_unit = max(1e-3, fitting * self.zoom)
        x, y = self.project(corners)[:, :2].T
        self.box_on_screen = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))

    # ------------------------------------------------------------------ positions
    @property
    def is_empty(self) -> bool:
        return self.region.width <= 0 or self.region.height <= 0

    def project(self, points: np.ndarray) -> np.ndarray:
        """3D points as (screen x, screen y, depth, perspective factor).

        The depth grows away from the viewer and is 0 at the center of the box. The
        factor is how much larger things look than they do there.
        """
        camera = self.camera
        relative = points - 0.5 * self.bounds
        depth = relative @ camera.forward
        factor = camera.distance / np.maximum(camera.distance + depth, 0.25 * camera.distance)
        scale = factor * self.pixels_per_unit
        return np.stack(
            [
                self.region.center_x + (relative @ camera.right) * scale,
                self.region.center_y + (relative @ camera.up) * scale,
                depth,
                factor,
            ],
            axis=-1,
        )

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        """Screen x and y of points in the simulation."""
        if self.dimensions == 3:
            return self.project(points)[..., :2]
        return np.stack(
            [
                self._origin[0] + points[..., 0] * self.pixels_per_unit,
                self._origin[1] + points[..., 1] * self.pixels_per_unit,
            ],
            axis=-1,
        )

    def screen_matrix(self) -> np.ndarray:
        """4x4 matrix from a point in the simulation to screen coordinates.

        For ``x, y, _, w = matrix @ (*point, 1)``, with z = 0 in 2D, the screen position
        is ``(x / w, y / w)``, as ``to_screen`` gives. The third row is zeros.
        """
        matrix = np.zeros((4, 4))
        matrix[3, 3] = 1.0
        if self.dimensions == 2:
            matrix[0, 0] = matrix[1, 1] = self.pixels_per_unit
            matrix[0, 3], matrix[1, 3] = self._origin
            return matrix
        camera = self.camera
        center = 0.5 * self.bounds
        # w is (distance + depth) / distance. project() limits it from below, but that
        # never applies inside the box.
        matrix[3, :3] = camera.forward / camera.distance
        matrix[3, 3] = 1.0 - center @ camera.forward / camera.distance
        for row, axis, middle in (
            (0, camera.right, self.region.center_x),
            (1, camera.up, self.region.center_y),
        ):
            matrix[row, :3] = self.pixels_per_unit * axis + middle * matrix[3, :3]
            matrix[row, 3] = -self.pixels_per_unit * (axis @ center) + middle * matrix[3, 3]
        return matrix

    def to_physics(self, x: float, y: float) -> np.ndarray | None:
        """Place in the simulation at a screen position.

        In 3D that is on the plane through the middle of the box that faces the viewer,
        moved inside the box if needed, or ``None`` beside the box.
        """
        if self.dimensions == 2:
            offset = np.array([x - self._origin[0], y - self._origin[1]])
            return offset / self.pixels_per_unit
        left, right, bottom, top = self.box_on_screen
        if not (left <= x <= right and bottom <= y <= top):
            return None
        scale = max(self.pixels_per_unit, 1e-9)
        place = (
            0.5 * self.bounds
            + (x - self.region.center_x) / scale * self.camera.right
            + (y - self.region.center_y) / scale * self.camera.up
        )
        margin = 1e-3
        return np.clip(place, margin, np.maximum(margin, self.bounds - margin))

    def pixels_per_unit_at(self, points: np.ndarray) -> np.ndarray:
        """``pixels_per_unit`` is for the middle of the box. In 3D, nearer is larger."""
        if self.dimensions == 3:
            return self.pixels_per_unit * self.project(points)[..., 3]
        return np.full(points.shape[:-1], self.pixels_per_unit)
