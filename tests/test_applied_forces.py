"""Applied forces reported by the inventory stay with the right entity."""

import numpy as np
import pytest

from physics_sim import Ball, CircleObstacle, DragForce, LinearGravityForce, NumpyPhysicsEngine

G = 9.81


def _ball(name: str, mass: float, dims: int) -> Ball:
    x = 2.0 + 3.0 * mass
    return Ball(
        np.array([x, 50.0, 50.0][:dims]), np.zeros(dims), radius=0.2, mass=mass, entity_id=name
    )


def _engine(dims: int, count: int = 4) -> NumpyPhysicsEngine:
    engine = NumpyPhysicsEngine(bounds=(200.0,) * dims)
    engine.add_entity(
        CircleObstacle(np.array([1.0, 1.0, 1.0][:dims]), radius=0.5, entity_id="wall")
    )
    for i in range(count):
        engine.add_entity(_ball(f"b{i}", i + 1.0, dims))
    engine.add_force(LinearGravityForce())
    return engine


def _weights(engine: NumpyPhysicsEngine) -> dict[str, list[float]]:
    return {
        entry["id"]: [force["magnitude"] for force in entry["applied_forces"]]
        for entry in engine.get_inventory_data()
    }


def _expected(*numbers: int) -> dict:
    return {f"b{i}": pytest.approx([(i + 1.0) * G]) for i in numbers}


pytestmark = pytest.mark.parametrize("dims", [2, 3])


def test_each_ball_reports_its_own_force(dims):
    engine = _engine(dims)
    engine.step(1e-3)
    assert _weights(engine) == _expected(0, 1, 2, 3)


def test_no_forces_before_the_first_step(dims):
    assert _weights(_engine(dims)) == {f"b{i}": [] for i in range(4)}


@pytest.mark.parametrize("removed", ["wall", "b0", "b3"])
def test_forces_follow_balls_moved_by_a_removal(dims, removed):
    engine = _engine(dims)
    engine.step(1e-3)
    engine.remove_entity(removed)
    assert _weights(engine) == _expected(*(i for i in range(4) if f"b{i}" != removed))


def test_ball_added_after_a_step_has_no_forces_until_the_next(dims):
    engine = _engine(dims)
    engine.step(1e-3)
    engine.remove_entity("b3")
    engine.add_entity(_ball("b3", 4.0, dims))
    assert _weights(engine) == {**_expected(0, 1, 2), "b3": []}
    engine.step(1e-3)
    assert _weights(engine) == _expected(0, 1, 2, 3)


def test_forces_survive_storage_growth(dims):
    engine = _engine(dims, count=10)
    engine.step(1e-3)
    for i in range(10, 40):  # beyond the initial capacity, more than once
        engine.add_entity(_ball(f"b{i}", i + 1.0, dims))
    assert _weights(engine) == {**_expected(*range(10)), **{f"b{i}": [] for i in range(10, 40)}}


def test_clearing_the_engine_forgets_forces(dims):
    engine = _engine(dims)
    engine.step(1e-3)
    engine.clear()
    engine.add_entity(_ball("b0", 1.0, dims))
    assert _weights(engine) == {"b0": []}


def test_forces_are_listed_in_order_and_replaced_each_step(dims):
    engine = _engine(dims)
    drag = DragForce()
    engine.add_force(drag)
    engine.step(1e-3)
    engine.step(1e-3)
    names = [f["name"] for f in engine.get_inventory_data()[0]["applied_forces"]]
    assert names == [force.name for force in engine.get_forces()] and len(names) == 2
    engine.remove_force(drag)
    engine.step(1e-3)
    assert _weights(engine) == _expected(0, 1, 2, 3)
