"""Selection geometry: circle tests and click hit testing."""

import math
from collections.abc import Callable, Iterable

CLICK_MAX_PX = 6.0
MIN_HIT_PX = 7.0


def is_click(radius_px: float) -> bool:
    """A press that moved less than this is a click rather than a circle."""
    return radius_px < CLICK_MAX_PX


def entities_in_circle(
    points: Iterable[tuple[str, float, float]], cx: float, cy: float, radius: float
) -> list[str]:
    """Ids whose center is inside the circle, including exactly on its edge."""
    return [
        entity_id
        for entity_id, x, y in points
        if math.hypot(x - cx, y - cy) <= radius
    ]


def hit_test_2d(
    x: float, y: float, render_data: list[dict], min_radius: float
) -> str | None:
    """Entity under a point, in physics units.

    On overlap the smallest shape wins, so a ball resting on a large obstacle
    stays clickable. Ties go to the nearest center.
    """
    hits: list[tuple[float, float, str]] = []
    for data in render_data:
        px, py = float(data["position"][0]), float(data["position"][1])
        distance = math.hypot(x - px, y - py)
        if "radius" in data:
            radius = float(data["radius"])
            inside = distance <= max(radius, min_radius)
            area = math.pi * radius * radius
        else:
            width, height = float(data["width"]), float(data["height"])
            inside = (
                abs(x - px) <= max(width / 2.0, min_radius)
                and abs(y - py) <= max(height / 2.0, min_radius)
            )
            area = width * height
        if inside:
            hits.append((area, distance, data["id"]))
    return min(hits)[2] if hits else None


def hit_test_3d(
    sx: float,
    sy: float,
    render_data: list[dict],
    project: Callable[[float, float, float], tuple[float, float, float, float]],
    scale: float,
) -> str | None:
    """Entity under a screen point. The one nearest the camera wins."""
    hits: list[tuple[float, float, str]] = []
    for data in render_data:
        x, y, z = (float(c) for c in data["position"])
        px, py, z_cam, perspective = project(x, y, z)
        if "radius" in data:
            body = float(data["radius"])
        else:
            body = 0.5 * math.sqrt(
                float(data["width"]) ** 2
                + float(data["height"]) ** 2
                + float(data["depth"]) ** 2
            )
        distance = math.hypot(px - sx, py - sy)
        if distance <= max(body * scale * perspective, MIN_HIT_PX):
            hits.append((z_cam, distance, data["id"]))
    return min(hits)[2] if hits else None
