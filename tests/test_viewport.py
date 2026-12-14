"""Where things are on screen (no Kivy needed)."""

import subprocess
import sys

import numpy as np
import pytest

from physics_sim.core import LayoutRegion, Viewport

REGION = LayoutRegion(30, 20, 900, 600)
BOUNDS = (12.0, 8.0, 6.0)


def _viewport(dims: int = 3) -> Viewport:
    return Viewport(REGION, BOUNDS[:dims])


def test_2d_area_is_centered_and_fits():
    viewport = _viewport(2)
    assert viewport.dimensions == 2 and viewport.pixels_per_unit == 75.0
    corners = viewport.to_screen(np.array([(0.0, 0.0), (12.0, 8.0)]))
    np.testing.assert_allclose(corners, [(30, 20), (930, 620)])
    viewport.set_region(0, 0, 1000, 400)
    np.testing.assert_allclose(viewport.to_screen(np.array([6.0, 4.0])), (500, 200))


@pytest.mark.parametrize("dims", [2, 3])
def test_screen_points_lead_back_to_the_same_place(dims):
    viewport = _viewport(dims)
    viewport.orbit(0.7, -0.3)
    center = np.array(BOUNDS[:dims]) / 2
    # In 3D a screen point stands for the plane through the middle of the box
    offset = np.array([1.0, -0.5]) if dims == 2 else viewport.camera.right - 0.5 * viewport.camera.up
    x, y = viewport.to_screen(center + offset)
    np.testing.assert_allclose(viewport.to_physics(x, y), center + offset, atol=1e-9)


@pytest.mark.parametrize("dims", [2, 3])
def test_screen_matrix_agrees_with_to_screen(dims):
    viewport = _viewport(dims)
    rng = np.random.default_rng(5)
    for change in (
        lambda: None,
        lambda: viewport.orbit(0.9, 0.4),
        lambda: viewport.zoom_by(1.7),
        lambda: viewport.set_region(10, 40, 500, 700),
    ):
        change()
        matrix = viewport.screen_matrix()
        assert matrix.shape == (4, 4)
        np.testing.assert_array_equal(matrix[2], 0.0)
        points = rng.uniform(0.0, 1.0, (50, dims)) * np.array(BOUNDS[:dims])
        homogeneous = np.concatenate([points, np.zeros((50, 3 - dims)), np.ones((50, 1))], axis=1)
        x, y, _, w = (homogeneous @ matrix.T).T
        np.testing.assert_allclose(np.stack([x / w, y / w], axis=-1), viewport.to_screen(points), atol=1e-6)


def test_points_beside_the_box_have_no_place_in_3d():
    assert _viewport().to_physics(31.0, 21.0) is None


def test_projection_gives_depth_and_size():
    viewport = _viewport()
    center = np.array(BOUNDS) / 2
    near = center + 2.0 * viewport.camera.towards_viewer
    far = center - 2.0 * viewport.camera.towards_viewer
    (x1, y1, depth1, factor1), (x2, y2, depth2, factor2) = viewport.project(np.array([near, far]))
    np.testing.assert_allclose([x1, y1], [x2, y2], atol=1e-9)
    assert depth1 == pytest.approx(-2.0) and depth2 == pytest.approx(2.0)
    assert factor1 > 1.0 > factor2
    np.testing.assert_allclose(
        viewport.pixels_per_unit_at(np.array([near, far])),
        viewport.pixels_per_unit * np.array([factor1, factor2]),
    )
    # A point moved sideways by one unit moves by that many pixels
    moved = viewport.to_screen(near + viewport.camera.right) - viewport.to_screen(near)
    assert np.hypot(*moved) == pytest.approx(viewport.pixels_per_unit * factor1)


def test_2d_scale_is_the_same_everywhere():
    points = np.array([(1.0, 1.0), (9.0, 7.0)])
    np.testing.assert_allclose(_viewport(2).pixels_per_unit_at(points), [75.0, 75.0])


def test_camera_axes_are_perpendicular_and_box_bounds_contain_the_box():
    viewport = _viewport()
    for _ in range(5):
        viewport.orbit(1.1, 0.2)
        camera = viewport.camera
        axes = np.stack([camera.right, camera.up, camera.towards_viewer])
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(camera.forward, -camera.towards_viewer)
        corners = np.stack(np.meshgrid(*[(0.0, b) for b in BOUNDS]), axis=-1).reshape(-1, 3)
        x, y = viewport.to_screen(corners).T
        left, right, bottom, top = viewport.box_on_screen
        np.testing.assert_allclose([x.min(), x.max(), y.min(), y.max()], [left, right, bottom, top])


def test_elevation_and_zoom_are_limited():
    viewport = _viewport()
    viewport.orbit(0.0, 10.0)
    assert viewport.elevation < np.pi / 2
    viewport.zoom_by(1000.0)
    assert viewport.zoom == 3.5
    viewport.zoom_by(1e-6)
    assert viewport.zoom == 0.35


def test_revision_changes_with_every_change():
    viewport = _viewport()
    changes = [
        lambda: viewport.orbit(0.1, 0.0),
        lambda: viewport.zoom_by(1.1),
        lambda: viewport.set_region(0, 0, 400, 300),
        lambda: viewport.set_bounds((5.0, 5.0)),
    ]
    for change in changes:
        before = viewport.revision
        change()
        assert viewport.revision != before
    assert viewport.dimensions == 2


def test_empty_region_is_harmless():
    viewport = Viewport(LayoutRegion(0, 0, 0, 0), BOUNDS)
    assert viewport.is_empty
    viewport.orbit(0.1, 0.1)
    assert np.isfinite(viewport.to_screen(np.array(BOUNDS))).all()


@pytest.mark.parametrize("bounds", [(1.0,), (1.0, 2.0, 3.0, 4.0), (0.0, 1.0)])
def test_invalid_bounds_are_rejected(bounds):
    with pytest.raises(ValueError):
        Viewport(REGION, bounds)


def test_core_imports_without_kivy():
    code = "import sys, physics_sim.core; sys.exit(1 if 'kivy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
