"""Merging partial scenes into a running engine."""

import numpy as np
import pytest
from scene_fixtures import make_scene

from physics_sim import (
    Ball,
    DragForce,
    ExplosionImpulseForce,
    LinearGravityForce,
    NumpyPhysicsEngine,
    VortexForce,
)
from physics_sim.core import ImportReport
from physics_sim.scene.model import SceneFileError

DIMS = (2, 3)
BOUNDS = (20.0, 10.0, 10.0)


def _engine(dims):
    return NumpyPhysicsEngine(bounds=BOUNDS[:dims])


def _ball(dims, entity_id, x=2.0):
    return Ball(
        position=np.array([x, 3.0, 4.0][:dims]),
        velocity=np.zeros(dims),
        entity_id=entity_id,
    )


def _partial(dims, x=5.0, entity_id="new1", forces=()):
    source = _engine(dims)
    source.add_entity(_ball(dims, entity_id, x=x))
    for force in forces:
        source.add_force(force)
    return source.export_scene(kind="partial")


def _ids(engine):
    return [d["id"] for d in engine.get_render_data()]


@pytest.mark.parametrize("dims", DIMS)
def test_merge_adds_to_existing_entities(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "old1"))
    before = engine.get_render_data()
    report = engine.import_scene(_partial(dims), "merge")
    assert report == ImportReport(added=1)
    assert _ids(engine) == ["old1", "new1"]
    assert engine.get_render_data()[0] == before[0]


@pytest.mark.parametrize("dims", DIMS)
def test_merge_keeps_all_fixture_entities_in_order(dims):
    engine = _engine(dims)
    scene = make_scene(dims, "partial")
    scene.forces = []
    report = engine.import_scene(scene, "merge")
    assert report.added == 4
    assert _ids(engine) == scene.order


@pytest.mark.parametrize("dims", DIMS)
def test_id_clash_gets_new_id(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "same"))
    report = engine.import_scene(_partial(dims, entity_id="same"), "merge")
    assert report.ids_reassigned == 1
    ids = _ids(engine)
    assert len(ids) == len(set(ids)) == 2
    assert ids[0] == "same"
    added = engine.get_render_data()[1]
    assert added["position"][0] == 5.0
    assert report.new_ids == {"same": ids[1]}
    assert report.skipped_ids == []


@pytest.mark.parametrize("dims", DIMS)
def test_merging_same_scene_twice(dims):
    engine = _engine(dims)
    scene = make_scene(dims, "partial")
    scene.forces = []
    first = engine.import_scene(scene, "merge")
    second = engine.import_scene(scene, "merge")
    assert first.ids_reassigned == 0
    assert second.ids_reassigned == 4
    ids = _ids(engine)
    assert len(ids) == len(set(ids)) == 8
    assert first.new_ids == {}
    assert [second.new_ids[i] for i in scene.order] == ids[4:]


@pytest.mark.parametrize("dims", DIMS)
def test_out_of_bounds_center_skipped(dims):
    engine = _engine(dims)
    source = NumpyPhysicsEngine(bounds=(40.0, 10.0, 10.0)[:dims])
    source.add_entity(_ball(dims, "far", x=30.0))
    source.add_entity(_ball(dims, "near", x=4.0))
    report = engine.import_scene(source.export_scene(kind="partial"), "merge")
    assert report.added == 1
    assert report.skipped_out_of_bounds == 1
    assert _ids(engine) == ["near"]
    assert report.skipped_ids == ["far"]
    assert report.new_ids == {}


@pytest.mark.parametrize("dims", DIMS)
def test_skipped_entity_does_not_count_as_reassigned(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "same"))
    source = NumpyPhysicsEngine(bounds=(40.0, 10.0, 10.0)[:dims])
    source.add_entity(_ball(dims, "same", x=30.0))
    report = engine.import_scene(source.export_scene(kind="partial"), "merge")
    assert report.ids_reassigned == 0
    assert report.skipped_out_of_bounds == 1
    assert report.new_ids == {}
    assert report.skipped_ids == ["same"]


@pytest.mark.parametrize("dims", DIMS)
def test_center_exactly_on_boundary_is_kept(dims):
    engine = _engine(dims)
    report = engine.import_scene(_partial(dims, x=20.0), "merge")
    assert report.added == 1
    assert report.skipped_out_of_bounds == 0


@pytest.mark.parametrize("dims", DIMS)
def test_unique_force_replaced_in_place(dims):
    engine = _engine(dims)
    center = [1.0, 2.0, 3.0][:dims]
    gravity, drag = LinearGravityForce(), DragForce()
    old = VortexForce(center=center, strength=1.0)
    for force in (gravity, old, drag):
        engine.add_force(force)
    scene = _partial(dims, forces=[VortexForce(center=center, strength=9.0)])
    report = engine.import_scene(scene, "merge")
    forces = engine.get_forces()
    assert forces[0] is gravity
    assert isinstance(forces[1], VortexForce) and forces[1] is not old
    assert forces[1].strength == 9.0
    assert forces[2] is drag
    assert report.forces_replaced == ["Vortex"]
    assert report.forces_added == []


@pytest.mark.parametrize("dims", DIMS)
def test_explosion_is_added_not_replaced(dims):
    engine = _engine(dims)
    center = [1.0, 2.0, 3.0][:dims]
    engine.add_force(ExplosionImpulseForce(center=center))
    report = engine.import_scene(
        _partial(dims, forces=[ExplosionImpulseForce(center=center)]), "merge"
    )
    assert len(engine.get_forces()) == 2
    assert report.forces_added == ["Explosion"]
    assert report.forces_replaced == []


@pytest.mark.parametrize("dims", DIMS)
def test_new_unique_force_is_added(dims):
    engine = _engine(dims)
    report = engine.import_scene(_partial(dims, forces=[DragForce()]), "merge")
    assert report.forces_added == [DragForce.get_name()]
    assert len(engine.get_forces()) == 1


def test_dimension_mismatch_raises_value_error():
    with pytest.raises(ValueError, match="3D.*2D"):
        _engine(2).import_scene(make_scene(3, "partial"), "merge")


@pytest.mark.parametrize("dims", DIMS)
def test_invalid_force_leaves_engine_unchanged(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "old1"))
    scene = _partial(dims, forces=[DragForce()])
    scene.forces[0].type = "Nope"
    with pytest.raises(SceneFileError):
        engine.import_scene(scene, "merge")
    assert _ids(engine) == ["old1"]
    assert engine.get_forces() == []


@pytest.mark.parametrize("dims", DIMS)
def test_invalid_entity_leaves_engine_unchanged(dims):
    engine = _engine(dims)
    engine.add_force(DragForce())
    scene = _partial(dims)
    scene.groups["ball"]["radius"][0] = -1.0
    with pytest.raises(ValueError):
        engine.import_scene(scene, "merge")
    assert _ids(engine) == []
    assert len(engine.get_forces()) == 1


@pytest.mark.parametrize("dims", DIMS)
def test_empty_partial_scene_changes_nothing(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "old1"))
    empty = _engine(dims).export_scene(kind="partial")
    assert engine.import_scene(empty, "merge") == ImportReport()
    assert _ids(engine) == ["old1"]


@pytest.mark.parametrize("dims", DIMS)
def test_merged_engine_still_steps(dims):
    engine = _engine(dims)
    engine.add_entity(_ball(dims, "old1"))
    engine.import_scene(_partial(dims, forces=[LinearGravityForce()]), "merge")
    engine.step(1.0 / 60.0)
    assert len(engine.get_inventory_data()) == 2
