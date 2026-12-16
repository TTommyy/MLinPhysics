import numpy as np
import pytest

from physics_sim.core import BallStates
from physics_sim.simulation.blending import blend


def _states(dims, ids, offset):
    n = len(ids)
    positions = np.arange(n * dims, dtype=float).reshape(n, dims) + offset
    orientations = np.arange(n, dtype=float) + offset if dims == 2 else positions * 0.5
    return BallStates(ids=ids, positions=positions, orientations=orientations)


def _entities(dims):
    zero = (0.0,) * dims
    orientation = 0.0 if dims == 2 else zero
    return [
        {"id": "a", "position": zero, "orientation": orientation},
        {"id": "wall", "position": (9.0,) * dims},
        {"id": "late", "position": (7.0,) * dims, "orientation": orientation},
        {"id": "b", "position": zero, "orientation": orientation},
    ]


@pytest.mark.parametrize("dims", [2, 3])
def test_blend(dims):
    before, after = _states(dims, ["a", "b"], 0.0), _states(dims, ["b", "a"], 4.0)
    entities = _entities(dims)
    blend(entities, before, after, 0.25)
    a, b = entities[0], entities[3]
    assert isinstance(a["position"], tuple)
    assert a["position"] == pytest.approx(0.75 * before.positions[0] + 0.25 * after.positions[1])
    assert b["position"] == pytest.approx(0.75 * before.positions[1] + 0.25 * after.positions[0])
    expected = 0.75 * before.orientations[0] + 0.25 * after.orientations[1]
    if dims == 2:
        assert isinstance(a["orientation"], float)
    else:
        assert isinstance(a["orientation"], tuple)
    assert a["orientation"] == pytest.approx(expected)


@pytest.mark.parametrize("dims", [2, 3])
def test_blend_ends(dims):
    before, after = _states(dims, ["a", "b"], 0.0), _states(dims, ["a", "b"], 4.0)
    for part, state in ((0.0, before), (1.0, after)):
        entities = _entities(dims)
        blend(entities, before, after, part)
        assert entities[0]["position"] == tuple(state.positions[0].tolist())
        assert np.array_equal(entities[3]["orientation"], state.orientations[1])


@pytest.mark.parametrize("dims", [2, 3])
def test_blend_skips_what_is_not_in_both(dims):
    before, after = _states(dims, ["a", "b"], 0.0), _states(dims, ["a", "b", "late"], 4.0)
    entities = _entities(dims)
    blend(entities, before, after, 0.5)
    assert entities[1] == _entities(dims)[1]
    assert entities[2] == _entities(dims)[2]
