"""What entities look like on screen, checked on the rendered pixels."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import KivyRenderer
from physics_sim.core import LayoutRegion
from physics_sim.textures import TEXTURE_STYLES, EntityTextures

SIZE = (480, 360)


def _renderer(dims=3, **textures):
    return KivyRenderer(
        LayoutRegion(0, 0, *SIZE),
        12.0,
        8.0,
        sim_depth=6.0,
        dimensions=dims,
        textures=EntityTextures(**textures),
    )


def _pixels(renderer):
    fbo = Fbo(size=SIZE, with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(renderer.entities_group)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4).astype(int)
    fbo.remove(renderer.entities_group)
    return pixels


def _ball(i, pos, rotating=True, static=False, radius=0.6):
    data = {
        "id": f"b{i}",
        "render_type": "sphere_static" if static else "sphere",
        "position": pos,
        "radius": radius,
        "color": (40 * i % 256, 90, 200 - 30 * i % 200),
    }
    if not static:
        data.update(enable_rotation=rotating, orientation=(0.4 * i, 1.0, -0.3 * i))
    return data


def _box(i, pos, size=1.5):
    return {
        "id": f"box{i}",
        "render_type": "box",
        "position": pos,
        "width": size,
        "height": size,
        "depth": size * 1.3,
        "color": (20, 160, 60),
    }


BALLS = [_ball(i, (1.5 + 1.7 * i, 2.0 + 0.8 * i, 1.0 + 0.7 * i)) for i in range(6)]
FRAMES = {
    "balls": BALLS,
    "reversed": BALLS[::-1],
    "fewer balls": BALLS[:2],
    "rotation off": [dict(b, enable_rotation=False) for b in BALLS],
    "on the floor, no shadow": [dict(b, position=(*b["position"][:2], 0.1)) for b in BALLS],
    "box behind": [_ball(1, (6.0, 2.0, 3.0)), _box(1, (6.0, 6.0, 3.0)), _ball(2, (4.0, 3.0, 2.0))],
    "box in front": [_ball(1, (6.0, 6.0, 3.0)), _box(1, (6.0, 2.0, 3.0)), _ball(2, (4.0, 3.0, 2.0))],
    "two boxes": [_box(1, (3.0, 3.0, 2.0)), _box(2, (8.0, 5.0, 3.0), size=2.0)],
    "static sphere": [_ball(3, (6.0, 4.0, 3.0), static=True), _ball(4, (3.0, 4.0, 3.0))],
    "same depth": [_ball(i, (6.0, 4.0, 3.0), radius=0.4 + 0.2 * i) for i in range(3)],
    "nothing": [],
}


def _assert_same_as_fresh(renderer, data, label):
    fresh = _renderer()
    fresh.camera_azimuth, fresh.camera_elevation = renderer.camera_azimuth, renderer.camera_elevation
    fresh._update_camera_basis()
    fresh.selected_entity_ids = renderer.selected_entity_ids
    fresh.render_entities(data)
    difference = np.abs(_pixels(renderer) - _pixels(fresh)).max()
    assert difference == 0, (label, difference)


def check_every_frame_matches_a_fresh_renderer():
    renderer = _renderer()
    for before in FRAMES:
        for after in FRAMES:
            renderer.render_entities(FRAMES[before])
            renderer.render_entities(FRAMES[after])
            _assert_same_as_fresh(renderer, FRAMES[after], (before, after))


def check_selection_is_updated():
    renderer = _renderer()
    frame = FRAMES["box behind"]
    renderer.render_entities(frame)
    plain = _pixels(renderer)
    renderer.selected_entity_ids = {"b1", "box1"}
    renderer.render_entities(frame)
    assert np.abs(_pixels(renderer) - plain).max() > 0
    _assert_same_as_fresh(renderer, frame, "selected")
    renderer.selected_entity_ids = set()
    renderer.render_entities(frame)
    assert np.abs(_pixels(renderer) - plain).max() == 0


def check_camera_move_updates_every_shape():
    renderer = _renderer()
    frame = FRAMES["box behind"]
    for elevation in (0.0, -0.9, 0.8):  # includes looking up from below the floor
        renderer.render_entities(frame)
        renderer.orbit_camera(1.1, elevation)
        renderer.render_entities(frame)
        _assert_same_as_fresh(renderer, frame, elevation)


def check_color_change_is_drawn():
    renderer = _renderer()
    renderer.render_entities(BALLS + FRAMES["two boxes"])
    recolored = [dict(d, color=(250, 120, 5)) for d in BALLS + FRAMES["two boxes"]]
    renderer.render_entities(recolored)
    _assert_same_as_fresh(renderer, recolored, "recolored")


def check_color_list_changed_in_place_is_drawn():
    color = [200, 40, 40]
    balls = [dict(b, color=color) for b in BALLS]
    renderer = _renderer()
    renderer.render_entities(balls)
    color[:] = [40, 40, 200]
    renderer.render_entities(balls)
    _assert_same_as_fresh(renderer, [dict(b, color=(40, 40, 200)) for b in BALLS], "in place")


def check_missing_color_is_drawn_gray():
    missing, _ = _draw([dict(BALLS[0], color=None)], 3)
    gray, _ = _draw([dict(BALLS[0], color=(128, 128, 128))], 3)
    assert np.abs(missing - gray).max() <= 1  # 128 is half a step off exact gray


def check_switching_modes_clears_the_other_modes_shapes():
    flat = [{"id": "f", "render_type": "circle", "position": (4.0, 4.0), "radius": 1.0, "color": (9, 9, 200)}]
    renderer = _renderer()
    renderer.render_entities(BALLS)
    renderer.set_dimensions(2)
    renderer.render_entities(flat)
    flat_only = _renderer(2)
    flat_only.render_entities(flat)
    assert np.abs(_pixels(renderer) - _pixels(flat_only)).max() == 0
    renderer.set_dimensions(3)
    renderer.render_entities(BALLS)
    _assert_same_as_fresh(renderer, BALLS, "back to 3D")


def _draw(data, dims=2, selected=(), **textures):
    renderer = _renderer(dims, **textures)
    renderer.selected_entity_ids = set(selected)
    renderer.render_entities(data)
    return _pixels(renderer)[..., :3], renderer


def _disc(i, x, y, r=1.0, color=(60, 120, 220), **extra):
    data = {"id": i, "render_type": "circle", "position": (x, y), "radius": r, "color": color}
    return {**data, **extra}


SCENE_2D = {
    "ball": _disc("ball", 2.0, 2.0),
    "rotating_ball": _disc("rotating_ball", 5.0, 2.0, enable_rotation=True, orientation=0.4),
    "circle": _disc("circle", 2.0, 6.0, render_type="circle_static"),
    "rectangle": {
        "id": "rectangle", "render_type": "rectangle", "position": (7.0, 6.0),
        "width": 3.0, "height": 1.5, "color": (200, 120, 40),
    },
}
SCENE_3D = {
    "ball": _ball(1, (2.0, 2.0, 3.0), rotating=False),
    "rotating_ball": _ball(2, (6.0, 2.0, 3.0)),
    "circle": _ball(3, (10.0, 2.0, 3.0), static=True),
    "rectangle": _box(1, (6.0, 6.0, 5.0)),
}


def check_each_setting_changes_only_its_entity_type():
    for dims, scene in ((2, SCENE_2D), (3, SCENE_3D)):
        for changed in scene:
            for name, data in scene.items():
                before, _ = _draw([data], dims)
                for style in set(TEXTURE_STYLES) - {"matte"}:
                    after, _ = _draw([data], dims, **{changed: style})
                    differs = np.abs(after - before).max() > 20
                    assert differs == (name == changed), (dims, changed, name, style)


def _extent(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def check_shapes_are_drawn_at_their_true_size():
    for style in TEXTURE_STYLES:
        for name, half_w, half_h in (("ball", 1.0, 1.0), ("circle", 1.0, 1.0), ("rectangle", 1.5, 0.75)):
            data = SCENE_2D[name]
            pixels, renderer = _draw([data], **{name: style})
            x, y = data["position"]
            expected = (
                renderer.physics_to_screen_x(x - half_w), renderer.physics_to_screen_x(x + half_w),
                renderer.physics_to_screen_y(y - half_h), renderer.physics_to_screen_y(y + half_h),
            )
            drawn = _extent(pixels.min(axis=2) < 225)
            np.testing.assert_allclose(drawn, expected, atol=1.5, err_msg=f"{style} {name}")


def _pattern_sign(body_point):
    return np.sign(np.prod(body_point))


def _rotation_matrix(rot_vec):
    angle = np.linalg.norm(rot_vec)
    if angle == 0:
        return np.eye(3)
    x, y, z = np.asarray(rot_vec) / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


# Compare marked pixels with the pattern computed from the ball's real surface
def _assert_pattern_follows(dims, orientation, azimuth=0.0):
    color = (200, 40, 40)
    position = (6.0, 4.0, 3.0)[:dims]
    data = {
        "id": "b", "render_type": "circle" if dims == 2 else "sphere", "position": position,
        "radius": 2.0, "color": color, "enable_rotation": True, "orientation": orientation,
    }
    renderer = _renderer(dims)
    renderer.orbit_camera(azimuth, 0.0)
    renderer.render_entities([data])
    pixels = _pixels(renderer)[..., :3]
    if dims == 2:
        cx, cy = (renderer.physics_to_screen_x(6.0), renderer.physics_to_screen_y(4.0))
        radius = 2.0 * renderer.scale
        axes = np.eye(3)
        rotation = _rotation_matrix((0.0, 0.0, orientation))
    else:
        cx, cy, _, factor = renderer.project_3d(*position)
        radius = 2.0 * renderer._scale_3d * factor
        axes = np.column_stack([renderer._cam_u, renderer._cam_v, renderer._cam_dir])
        rotation = _rotation_matrix(orientation)

    signs, whiteness = [], []
    for lx in np.linspace(-0.8, 0.8, 23):
        for ly in np.linspace(-0.8, 0.8, 23):
            if lx * lx + ly * ly > 0.7:
                continue
            world = axes @ np.array([lx, ly, np.sqrt(1.0 - lx * lx - ly * ly)])
            body = rotation.T @ world
            if np.abs(body).min() < 0.08:  # too close to a pattern edge
                continue
            r, g, _ = pixels[int(cy + ly * radius), int(cx + lx * radius)]
            signs.append(_pattern_sign(body))
            whiteness.append(g / r)
    signs, whiteness = np.array(signs), np.array(whiteness)
    assert (signs > 0).sum() > 30 and (signs < 0).sum() > 30
    assert whiteness[signs > 0].min() > whiteness[signs < 0].max() + 0.2, (dims, orientation)


def check_pattern_turns_with_the_ball():
    for angle in (0.0, 0.5, 2.0, -40.0):
        _assert_pattern_follows(2, angle)
    for rot_vec in ((0.0, 0.0, 0.0), (0.7, 0.0, 0.0), (0.0, 1.1, 0.0), (0.3, -1.2, 2.5), (-9.0, 7.0, 4.0)):
        for azimuth in (0.0, 1.3):
            _assert_pattern_follows(3, rot_vec, azimuth)


def check_pattern_is_visible_on_any_color_and_style():
    for color in ((0, 0, 0), (255, 255, 255), (128, 128, 128), (255, 220, 0), (20, 30, 140)):
        for style in TEXTURE_STYLES:
            ball = _disc("b", 6.0, 4.0, r=2.0, color=color, enable_rotation=True, orientation=0.0)
            pixels, renderer = _draw([ball], rotating_ball=style)
            cx, cy = int(renderer.physics_to_screen_x(6.0)), int(renderer.physics_to_screen_y(4.0))
            d = int(0.45 * renderer.scale)
            one, other = pixels[cy - d, cx + d].mean(), pixels[cy - d, cx - d].mean()
            assert abs(one - other) > 40, (color, style, one, other)


def check_ball_without_rotation_has_no_pattern():
    still, _ = _draw([_disc("b", 6.0, 4.0, orientation=0.0, enable_rotation=False)])
    turned, _ = _draw([_disc("b", 6.0, 4.0, orientation=1.0, enable_rotation=False)])
    assert (still == turned).all()


def check_nearer_shapes_cover_farther_ones():
    for data in (
        [_ball(1, (6.0, 1.0, 3.0), rotating=False), _ball(2, (6.0, 7.0, 3.0), rotating=False)],
        [_box(1, (6.0, 1.0, 3.0)), _box(2, (6.0, 7.0, 3.0))],
        [_ball(1, (6.0, 1.0, 3.0), rotating=False), _box(2, (6.0, 7.0, 3.0))],
    ):
        forward, _ = _draw(data, 3)
        backward, _ = _draw(data[::-1], 3)
        assert (forward == backward).all()


def check_selected_shapes_are_outlined_in_yellow():
    for dims, scene in ((2, SCENE_2D), (3, SCENE_3D)):
        for data in scene.values():
            for selected in ((), (data["id"],)):
                pixels, _ = _draw([data], dims, selected)
                r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
                yellow = ((r > 240) & (abs(g - 217) < 12) & (b < 40)).sum()
                assert (yellow > 30) == bool(selected), (dims, data["id"], selected, yellow)


def check_projecting_many_points_matches_one_by_one():
    renderer = _renderer()
    points = np.random.default_rng(1).uniform(-60.0, 60.0, (40, 5, 3))
    expected = [[renderer.project_3d(*p) for p in row] for row in points]
    np.testing.assert_allclose(
        renderer.project_points_3d(points), expected, rtol=1e-12, atol=1e-12
    )


def check_more_shapes_than_one_mesh_can_index():
    crowd = [_disc(f"b{i}", 2.0, 2.0, r=0.1) for i in range(20000)]
    last = _disc("last", 9.0, 6.0, color=(220, 30, 30))
    pixels, renderer = _draw([*crowd, last])
    x, y = renderer.physics_to_screen_x(9.0), renderer.physics_to_screen_y(6.0)
    r, g, b = pixels[int(y), int(x)]
    assert r > 120 and g < 90 and b < 90, (r, g, b)
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
