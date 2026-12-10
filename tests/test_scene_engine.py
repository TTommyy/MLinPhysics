"""Engine export and replace-mode import."""

from datetime import datetime

import numpy as np
import pytest

from physics_sim import (
    Ball,
    CircleObstacle,
    DragForce,
    ExplosionImpulseForce,
    Force,
    LinearGravityForce,
    NumpyPhysicsEngine,
    PairwiseDistancePBDForce,
    RectangleObstacle,
)
from physics_sim.scene.codec import read_scene, write_scene

DIMS = (2, 3)
DT = 1.0 / 60.0


def _bounds(dims):
    return (20.0, 10.0, 10.0)[:dims]


def _p(dims, *values):
    return np.array(values[:dims], dtype=np.float64)


def _ball(dims, entity_id="b1", x=2.0, rotating=True):
    return Ball(
        position=_p(dims, x, 3.0, 4.0),
        velocity=_p(dims, 0.5, -1.0, 0.25),
        radius=0.3,
        mass=2.5,
        color=(11, 22, 33),
        restitution=0.8,
        drag_coefficient=0.6,
        friction_coefficient=0.35,
        enable_rotation=rotating,
        angular_velocity=_p(3, 0.1, 0.2, 0.3) if dims == 3 else 0.7,
        orientation=_p(3, 0.4, 0.5, 0.6) if dims == 3 else 1.1,
        entity_id=entity_id,
    )


def _rect(dims, entity_id="r1"):
    return RectangleObstacle(
        position=_p(dims, 10.0, 5.0, 5.0),
        width=2.0,
        height=1.0,
        depth=1.5 if dims == 3 else None,
        color=(44, 55, 66),
        friction_coefficient=0.45,
        entity_id=entity_id,
    )


def _circle(dims, entity_id="c1"):
    return CircleObstacle(
        position=_p(dims, 15.0, 7.0, 3.0),
        radius=0.75,
        color=(77, 88, 99),
        friction_coefficient=0.15,
        entity_id=entity_id,
    )


def _world(dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims))
    engine.add_entity(_ball(dims))
    engine.add_entity(_rect(dims))
    engine.add_entity(_circle(dims))
    return engine


def _reload(engine, tmp_path, **export):
    path = tmp_path / "scene.pscene"
    write_scene(path, engine.export_scene(**export))
    scene = read_scene(path)
    fresh = NumpyPhysicsEngine(
        bounds=scene.bounds, bvh=scene.bvh_enabled, friction_enabled=scene.friction_enabled
    )
    fresh.import_scene(scene, "replace")
    return fresh


def _entity_fields(engine, entity_id):
    entity = engine.get_entity_for_editing(entity_id)
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in vars(entity).items()
        if k not in ("_applied_forces", "_acceleration")
    }


@pytest.mark.parametrize("dims", DIMS)
def test_full_round_trip_restores_every_field(tmp_path, dims):
    engine = _world(dims)
    fresh = _reload(engine, tmp_path)
    assert fresh.get_render_data() == engine.get_render_data()
    for entity_id in ("b1", "r1", "c1"):
        assert _entity_fields(fresh, entity_id) == _entity_fields(engine, entity_id)


@pytest.mark.parametrize("dims", DIMS)
def test_order_preserved_after_removal(dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims))
    for i, name in enumerate("abcd"):
        engine.add_entity(_ball(dims, name, x=2.0 + i))
    engine.remove_entity("b")
    assert engine.export_scene().order == ["a", "d", "c"]


def _busy_world(dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims))
    rng = np.random.default_rng(7)
    for i in range(12):
        pos = rng.uniform(1.0, 9.0, dims)
        engine.add_entity(
            Ball(
                position=pos,
                velocity=rng.uniform(-3.0, 3.0, dims),
                radius=0.3,
                enable_rotation=True,
                entity_id=f"ball{i}",
            )
        )
    engine.add_entity(_rect(dims))
    engine.add_entity(_circle(dims))
    engine.add_force(LinearGravityForce())
    engine.add_force(DragForce())
    engine.add_force(PairwiseDistancePBDForce())
    return engine


def _state(engine):
    return {
        e["id"]: (e["position"], e["velocity"], e["angular_velocity"], e["orientation"])
        for e in engine.get_inventory_data()
    }


@pytest.mark.parametrize("bvh", [True, False])
@pytest.mark.parametrize("dims", DIMS)
def test_loaded_copy_steps_identically(tmp_path, dims, bvh):
    engine = _busy_world(dims)
    engine = _reload(engine, tmp_path)  # exercise a real file
    if not bvh:
        scene = engine.export_scene()
        engine = NumpyPhysicsEngine(bounds=scene.bounds, bvh=False)
        engine.import_scene(scene, "replace")
    for _ in range(30):
        engine.step(DT)
    copy = _reload(engine, tmp_path)
    assert copy._bvh_enabled == bvh
    for _ in range(60):
        engine.step(DT)
        copy.step(DT)
    assert _state(copy) == _state(engine)


@pytest.mark.parametrize("dims", DIMS)
def test_finished_explosion_does_not_refire(tmp_path, dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims))
    engine.add_entity(_ball(dims))
    engine.add_force(ExplosionImpulseForce(center=_p(dims, 1.0, 1.0, 1.0), duration=0.05))
    for _ in range(10):
        engine.step(DT)
    copy = _reload(engine, tmp_path)
    assert copy.get_forces()[0].get_runtime_state() == engine.get_forces()[0].get_runtime_state()
    engine.step(DT)
    copy.step(DT)
    assert _state(copy) == _state(engine)


@pytest.mark.parametrize("dims", DIMS)
def test_running_explosion_continues(tmp_path, dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims))
    engine.add_entity(_ball(dims))
    engine.add_force(ExplosionImpulseForce(center=_p(dims, 1.0, 1.0, 1.0), duration=1.0))
    engine.step(DT)
    copy = _reload(engine, tmp_path)
    for _ in range(3):
        engine.step(DT)
        copy.step(DT)
    assert _state(copy) == _state(engine)


@pytest.mark.parametrize("dims", DIMS)
def test_partial_export_contains_only_selected(dims):
    engine = _world(dims)
    gravity, drag = LinearGravityForce(), DragForce()
    engine.add_force(gravity)
    engine.add_force(drag)
    scene = engine.export_scene(entity_ids=["c1"], forces=[drag], kind="partial")
    assert scene.kind == "partial"
    assert scene.order == ["c1"]
    assert set(scene.groups) == {"circle"}
    assert [f.type for f in scene.forces] == [type(drag).get_name()]


@pytest.mark.parametrize("dims", DIMS)
def test_empty_selections_export_nothing(dims):
    engine = _world(dims)
    engine.add_force(DragForce())
    scene = engine.export_scene(entity_ids=[], forces=[], kind="partial")
    assert scene.order == []
    assert scene.groups == {}
    assert scene.forces == []


def test_empty_engine_exports_empty_scene(tmp_path):
    fresh = _reload(NumpyPhysicsEngine(bounds=(5.0, 6.0)), tmp_path)
    assert fresh.get_render_data() == []
    assert fresh.bounds == (5.0, 6.0)


@pytest.mark.parametrize("dims", DIMS)
def test_export_records_engine_settings(dims):
    engine = NumpyPhysicsEngine(bounds=_bounds(dims), bvh=False, friction_enabled=False)
    scene = engine.export_scene(sim_time=3.5)
    assert scene.sim_time == 3.5
    assert scene.bvh_enabled is False
    assert scene.friction_enabled is False
    assert scene.dimensions == dims
    assert scene.bounds == _bounds(dims)


@pytest.mark.parametrize("dims", DIMS)
def test_export_unknown_entity_raises_value_error(dims):
    with pytest.raises(ValueError):
        _world(dims).export_scene(entity_ids=["missing"], kind="partial")


@pytest.mark.parametrize("dims", DIMS)
def test_export_foreign_force_raises_value_error(dims):
    with pytest.raises(ValueError):
        _world(dims).export_scene(forces=[DragForce()], kind="partial")


@pytest.mark.parametrize("dims", DIMS)
def test_unsupported_active_force_fails_export(dims):
    class Custom(Force):
        @classmethod
        def get_name(cls):
            return "Custom"

    engine = _world(dims)
    engine.add_force(Custom("Custom"))
    with pytest.raises(ValueError, match="Custom"):
        engine.export_scene()


@pytest.mark.parametrize("dims", DIMS)
def test_replace_with_other_bounds_raises(dims):
    scene = _world(dims).export_scene()
    other = NumpyPhysicsEngine(bounds=tuple(b + 1.0 for b in _bounds(dims)))
    with pytest.raises(ValueError):
        other.import_scene(scene, "replace")


def test_unknown_mode_raises():
    engine = _world(2)
    with pytest.raises(ValueError):
        engine.import_scene(engine.export_scene(), "swap")


def _corrupt(scene, how):
    ball = scene.groups["ball"]
    if how == "negative_radius":
        ball["radius"][0] = -1.0
    elif how == "nan_position":
        ball["position"][0, 0] = np.nan
    elif how == "zero_mass":
        ball["mass"][0] = 0.0
    elif how == "unknown_force":
        scene.forces[0].type = "Nope"


@pytest.mark.parametrize("corrupt", ["negative_radius", "nan_position", "zero_mass", "unknown_force"])
@pytest.mark.parametrize("dims", DIMS)
def test_invalid_scene_leaves_engine_unchanged(dims, corrupt):
    engine = _world(dims)
    engine.add_force(DragForce())
    before_force = engine.get_forces()[0]
    before = engine.get_render_data()
    scene = engine.export_scene()
    _corrupt(scene, corrupt)
    with pytest.raises(Exception):
        engine.import_scene(scene, "replace")
    assert engine.get_render_data() == before
    assert engine.get_forces() == [before_force]


@pytest.mark.parametrize("dims", DIMS)
def test_scene_inventory_includes_obstacles(dims):
    engine = _world(dims)
    data = engine.get_scene_inventory_data()
    assert [d["id"] for d in data] == ["b1", "r1", "c1"]
    assert [d["type"] for d in data] == ["BALL", "RECTANGLE_OBSTACLE", "CIRCLE_OBSTACLE"]
    assert data[0]["mass"] == 2.5
    assert data[0]["radius"] == 0.3
    assert data[0]["velocity"] == tuple(_p(dims, 0.5, -1.0, 0.25))
    assert data[1]["width"] == 2.0
    assert data[1]["height"] == 1.0
    assert data[1].get("depth") == (1.5 if dims == 3 else None)
    assert data[2]["radius"] == 0.75
    assert len(engine.get_inventory_data()) == 1


@pytest.mark.parametrize("dims", DIMS)
def test_export_stamps_current_time(dims):
    stamp = datetime.fromisoformat(_world(dims).export_scene().saved_at)
    assert stamp.tzinfo is not None
    assert abs((datetime.now().astimezone() - stamp).total_seconds()) < 5.0


@pytest.mark.parametrize("dims", DIMS)
def test_export_strips_author(dims):
    assert _world(dims).export_scene(author="  Ann  ").author == "Ann"
    assert _world(dims).export_scene(author="   ").author == ""
    assert _world(dims).export_scene().author == ""


def test_colors_are_sanitized_on_export():
    engine = NumpyPhysicsEngine(bounds=(20.0, 10.0))
    ball = _ball(2)
    ball.color = (300, -5, 12.4)
    engine.add_entity(ball)
    color = engine.export_scene().groups["ball"]["color"]
    assert color.dtype == np.uint8
    assert color.tolist() == [[255, 0, 12]]
