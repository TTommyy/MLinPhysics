import math

import numpy as np

from physics_sim.core import Viewport


class EntitySelector:
    """Handles entity selection via click detection and spatial queries (2D and 3D)."""

    def __init__(self):
        self.selected_entity_id: str | None = None
        self.selection_radius = 1  # Search radius in physics units

    def select_entity(
        self, click_pos: np.ndarray, render_data: list[dict]
    ) -> str | None:
        """Find and select entity ID closest to click position in physics space."""
        closest_id = None
        min_distance = float(self.selection_radius)
        click_arr = np.asarray(click_pos, dtype=np.float64)

        for data in render_data:
            pos = np.asarray(data["position"], dtype=np.float64)
            if pos.shape != click_arr.shape:
                continue
            distance = float(np.linalg.norm(pos - click_arr))
            if distance < min_distance:
                min_distance = distance
                closest_id = data["id"]

        self.selected_entity_id = closest_id
        return closest_id

    def select_entity_screen_3d(
        self,
        screen_x: float,
        screen_y: float,
        render_data: list[dict],
        viewport: Viewport,
    ) -> str | None:
        """Select closest projected 3D entity near screen click ``(screen_x, screen_y)``."""
        candidates: list[tuple[float, float, str]] = []

        for data in render_data:
            pos = data.get("position")
            if pos is None or len(pos) < 3:
                continue
            center = np.array(pos[:3], dtype=np.float64)
            sx, sy, z_cam, _ = viewport.project(center).tolist()
            scale = float(viewport.pixels_per_unit_at(center))
            dist_px = math.hypot(sx - screen_x, sy - screen_y)

            if "radius" in data:
                body_px = float(data["radius"]) * scale
            else:
                half_diag = 0.5 * math.sqrt(
                    float(data.get("width", 1.0)) ** 2
                    + float(data.get("height", 1.0)) ** 2
                    + float(data.get("depth", 1.0)) ** 2
                )
                body_px = half_diag * scale

            hit_px = max(
                body_px,
                float(self.selection_radius) * scale,
                10.0,
            )
            if dist_px <= hit_px:
                candidates.append((z_cam, dist_px, data["id"]))

        if not candidates:
            self.selected_entity_id = None
            return None

        # Prefer entity closest to camera (smallest z_cam), breaking ties by screen distance
        candidates.sort(key=lambda item: (item[0], item[1]))
        self.selected_entity_id = candidates[0][2]
        return self.selected_entity_id

    def get_selected_entity(self):
        """Get currently selected entity ID."""
        return self.selected_entity_id

    def clear_selection(self):
        """Clear current selection."""
        self.selected_entity_id = None

    def is_entity_selected(self) -> bool:
        """Check if any entity is currently selected."""
        return self.selected_entity_id is not None

    def set_selection_radius(self, radius: float):
        """Set the radius for entity detection."""
        self.selection_radius = radius
