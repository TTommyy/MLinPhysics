"""The parts of the NumPy engine work on an ``EntityStore``, without the engine."""

import numpy as np
import pytest

from physics_sim import Ball, CircleObstacle, LinearGravityForce, RectangleObstacle
from physics_sim.engines.numpy_engine.boundaries import Boundaries
from physics_sim.engines.numpy_engine.broadphase import Broadphase
from physics_sim.engines.numpy_engine.collision_solver import CollisionSolver
from physics_sim.engines.numpy_engine.constraints import Constraints
from physics_sim.engines.numpy_engine.energy import Energy
from physics_sim.engines.numpy_engine.entity_store import EntityStore
from physics_sim.engines.numpy_engine.force_system import ForceSystem
from physics_sim.engines.numpy_engine.integrator import Integrator

BOUNDS = (20.0, 20.0, 20.0)


def _ball(dims, name, x=5.0, vx=0.0, **kwargs):
    return Ball(
        position=np.array([x, 5.0, 5.0][:dims]),
        velocity=np.array([vx, 0.0, 0.0][:dims]),
        radius=0.5,
        entity_id=name,
        **kwargs,
    )


def _store(dims, *entities):
    store = EntityStore(dims)
    for entity in entities:
        store.add(entity)
    return store


def _arrays(store):
    """Every array of the store, so that a new one can't be forgotten in the tests."""
    arrays = {k: v for k, v in vars(store).items() if isinstance(v, np.ndarray)}
    for etype, props in store.type_properties.items():
        arrays |= {f"{etype.name} {key}": column for key, column in props.items()}
    return arrays | {"ids": store.ids}


def _row(store, entity_id):
    row = store.row_of(entity_id)
    return {name: np.copy(column[row]).tolist() for name, column in _arrays(store).items()}


def _mixed(dims, count):
    rng = np.random.default_rng(dims)
    for i in range(count):
        position = rng.uniform(1, 19, dims)
        if i % 3 == 0:
            yield RectangleObstacle(
                position, 1.0 + i, 2.0, depth=3.0 + i if dims == 3 else None, entity_id=f"e{i}"
            )
        elif i % 3 == 1:
            yield CircleObstacle(position, 1.0 + i, entity_id=f"e{i}")
        else:
            yield Ball(position, rng.normal(0, 1, dims), mass=1.0 + i, entity_id=f"e{i}")


@pytest.mark.parametrize("dims", (2, 3))
def test_store_keeps_every_value_when_it_grows_and_shrinks(dims):
    store = EntityStore(dims)
    expected = {}
    for i, entity in enumerate(_mixed(dims, 40)):
        store.add(entity)
        row = store.row_of(entity.id)
        store.accelerations[row] = i
        store.force_rows[row] = i
        expected[entity.id] = _row(store, entity.id)
    assert len({len(column) for column in _arrays(store).values()}) == 1

    for i in (0, 39, 7, 20, 1):
        store.remove(f"e{i}")
        del expected[f"e{i}"]
    assert store.count == len(expected) == 35
    assert {name: _row(store, name) for name in expected} == expected
    assert store.row_of("e7") is None and store.get("e7") is None


def test_store_refuses_the_same_id_twice():
    store = _store(2, _ball(2, "a"))
    with pytest.raises(ValueError, match="Duplicate"):
        store.add(_ball(2, "a"))
    assert store.count == 1


@pytest.mark.parametrize("dims", (2, 3))
def test_force_system_then_integrator(dims):
    store = _store(dims, _ball(dims, "a", mass=2.0))
    forces, dyn = ForceSystem(store), store.dynamic_mask[:1]
    gravity = LinearGravityForce([0.0] * (dims - 1) + [-10.0])
    forces.apply([gravity], 0.1, dyn)
    Integrator(store).move(0.1, dyn)
    assert store.velocities[0, -1] == pytest.approx(-1.0)
    assert store.positions[0, -1] == pytest.approx(4.9)

    ((applied,),) = forces.applied_to(np.array([0]))
    assert (applied["name"], applied["magnitude"]) == (gravity.name, pytest.approx(20.0))
    forces.clear()
    assert forces.applied_to(np.array([0])) == [[]]


@pytest.mark.parametrize("dims", (2, 3))
def test_constraints_set_velocities_from_the_distance_moved(dims):
    store = _store(dims, _ball(dims, "a"))
    previous = store.positions[:1] - 0.5
    Constraints(store).apply([], previous, 0.1, store.dynamic_mask[:1])
    assert store.velocities[0] == pytest.approx(np.full(dims, 5.0))


@pytest.mark.parametrize("dims", (2, 3))
def test_boundaries_put_balls_back_inside(dims):
    store = _store(dims, _ball(dims, "a", x=0.2, vx=-2.0, restitution=0.5))
    Boundaries(store).resolve(BOUNDS[:dims], friction_enabled=False)
    assert (store.positions[0, 0], store.velocities[0, 0]) == (0.5, 1.0)


@pytest.mark.parametrize("dims", (2, 3))
def test_broadphase_then_collision_solver(dims):
    store = _store(
        dims, _ball(dims, "a", 5.0, 1.0), _ball(dims, "far", 15.0), _ball(dims, "b", 5.8, -1.0)
    )
    energy = Energy(store).total([])["kinetic"]
    pairs = Broadphase(store).find_pairs(BOUNDS[:dims])
    assert pairs["ball_ball"].tolist() == [[0, 2]]
    assert len(pairs["ball_rect"]) == len(pairs["ball_circle"]) == 0

    CollisionSolver(store).resolve(pairs, friction_enabled=False)
    assert store.velocities[0, 0] < 0 < store.velocities[2, 0]
    assert store.positions[2, 0] - store.positions[0, 0] == pytest.approx(1.0)
    assert 0 < Energy(store).total([])["kinetic"] <= energy
