"""Selection state and selection geometry."""

from physics_sim import DragForce, ExplosionImpulseForce
from physics_sim.scene.geometry import (
    CLICK_MAX_PX,
    MIN_HIT_PX,
    entities_in_circle,
    hit_test_2d,
    hit_test_3d,
    is_click,
)
from physics_sim.scene.selection import SceneSelection


def _explosion():
    return ExplosionImpulseForce(center=(1.0, 1.0))


def test_toggle_entity_adds_then_removes():
    selection = SceneSelection()
    selection.toggle_entity("a")
    assert selection.entity_ids == frozenset({"a"})
    selection.toggle_entity("a")
    assert selection.entity_ids == frozenset()
    assert selection.is_empty


def test_add_entities_keeps_existing():
    selection = SceneSelection()
    selection.toggle_entity("a")
    selection.add_entities(["a", "b"])
    assert selection.entity_count == 2


def test_force_row_selects_all_instances():
    one, two, drag = _explosion(), _explosion(), DragForce()
    selection = SceneSelection()
    selection.toggle_force_type("Explosion", [one, drag, two])
    assert selection.force_count == 2
    assert selection.is_force_type_selected("Explosion")
    assert not selection.is_force_type_selected(DragForce.get_name())


def test_force_row_toggle_removes_all_instances():
    one, two = _explosion(), _explosion()
    selection = SceneSelection()
    selection.toggle_force_type("Explosion", [one, two])
    selection.toggle_force_type("Explosion", [one, two])
    assert selection.force_count == 0
    assert selection.forces == []


def test_forces_compared_by_identity():
    one, two = _explosion(), _explosion()
    selection = SceneSelection()
    selection.select_all([], [one, two, one])
    assert selection.force_count == 2
    assert selection.forces[0] is one
    assert selection.forces[1] is two


def test_select_all_and_clear():
    selection = SceneSelection()
    selection.select_all(["a", "b"], [DragForce()])
    assert (selection.entity_count, selection.force_count) == (2, 1)
    assert not selection.is_empty
    selection.clear()
    assert selection.is_empty


def test_force_only_selection_is_not_empty():
    selection = SceneSelection()
    selection.toggle_force_type(DragForce.get_name(), [DragForce()])
    assert not selection.is_empty


def test_center_on_edge_counts_as_inside():
    assert entities_in_circle([("a", 10.0, 0.0)], 0.0, 0.0, 10.0) == ["a"]


def test_center_outside_is_excluded_even_if_body_overlaps():
    assert entities_in_circle([("a", 10.1, 0.0)], 0.0, 0.0, 10.0) == []


def test_movement_under_threshold_is_click():
    assert CLICK_MAX_PX == 6.0
    assert is_click(5.9)
    assert not is_click(6.0)


BALL = {"id": "ball", "position": (5.0, 5.0), "radius": 0.5}
RECT = {"id": "rect", "position": (10.0, 5.0), "width": 4.0, "height": 2.0}
BIG = {"id": "big", "position": (5.0, 5.0), "radius": 3.0}


def test_rectangle_corner_is_hit_2d():
    assert hit_test_2d(11.9, 5.9, [RECT], 0.1) == "rect"


def test_outside_rectangle_corner_misses_2d():
    assert hit_test_2d(12.3, 6.3, [RECT], 0.1) is None


def test_empty_space_misses_2d():
    assert hit_test_2d(0.0, 0.0, [BALL, RECT], 0.1) is None


def test_tiny_ball_clickable_with_min_radius():
    tiny = {"id": "t", "position": (1.0, 1.0), "radius": 0.01}
    assert hit_test_2d(1.2, 1.0, [tiny], 0.3) == "t"
    assert hit_test_2d(1.2, 1.0, [tiny], 0.1) is None


def test_ball_on_top_of_obstacle_wins_2d():
    ball = {"id": "ball", "position": (6.0, 5.0), "radius": 0.5}
    # The click is closer to the big obstacle's center than to the ball's.
    assert hit_test_2d(5.6, 5.0, [BIG, ball], 0.1) == "ball"


def _flat_project(x, y, z):
    # sx, sy, z_cam, perspective factor
    return x * 10.0, y * 10.0, z, 1.0


def test_nearest_to_camera_wins_3d():
    near = {"id": "near", "position": (1.0, 1.0, 1.0), "radius": 0.5}
    far = {"id": "far", "position": (1.0, 1.0, 5.0), "radius": 0.5}
    assert hit_test_3d(10.0, 10.0, [far, near], _flat_project, 10.0) == "near"


def test_empty_space_misses_3d():
    ball = {"id": "b", "position": (1.0, 1.0, 1.0), "radius": 0.5}
    assert hit_test_3d(100.0, 100.0, [ball], _flat_project, 10.0) is None


def test_box_uses_half_diagonal_3d():
    box = {"id": "b", "position": (1.0, 1.0, 1.0), "width": 2.0, "height": 2.0, "depth": 2.0}
    assert hit_test_3d(10.0 + 17.0, 10.0, [box], _flat_project, 10.0) == "b"
    assert hit_test_3d(10.0 + 18.0, 10.0, [box], _flat_project, 10.0) is None


def test_small_entity_has_min_pixel_hit_3d():
    tiny = {"id": "t", "position": (1.0, 1.0, 1.0), "radius": 0.01}
    assert hit_test_3d(10.0 + MIN_HIT_PX, 10.0, [tiny], _flat_project, 10.0) == "t"
    assert hit_test_3d(10.0 + MIN_HIT_PX + 1.0, 10.0, [tiny], _flat_project, 10.0) is None
