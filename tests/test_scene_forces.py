"""Force <-> ForceRecord round trips."""

import math
import subprocess
import sys

import numpy as np
import pytest

from physics_sim import (
    CentralGravityForce,
    DragForce,
    ExplosionImpulseForce,
    Force,
    LinearGravityForce,
    PairwiseDistancePBDForce,
    SpringTetherPBDForce,
    VortexForce,
    WireConstraintPBDForce,
)
from physics_sim.core import ForceRecord
from physics_sim.scene.forces import force_from_record, force_to_record
from physics_sim.scene.model import SceneFileError

DIMS = (2, 3)


def _center(dims):
    return [1.5, 2.5, 3.5][:dims]


def _make_force(name, dims):
    center = _center(dims)
    if name == "central":
        return CentralGravityForce(
            center=center, center_mass=3.25, gravitational_constant=1.75
        )
    if name == "linear":
        acc = [1.5, -2.5] if dims == 2 else [1.5, 0.5, -2.5]
        return LinearGravityForce(acceleration=acc)
    if name == "drag":
        return DragForce(fluid_density=0.75, linear=False)
    if name == "vortex":
        return VortexForce(
            center=center, axis=[0.0, 1.0, 0.0], strength=7.5, falloff=1.25
        )
    if name == "wire":
        return WireConstraintPBDForce(center=center, radius=2.25)
    if name == "spring":
        return SpringTetherPBDForce(center=center, spring_k=9.5, rest_length=1.25)
    if name == "explosion":
        return ExplosionImpulseForce(
            center=center, peak_impulse=33.0, duration=1.5, falloff=0.75
        )
    return PairwiseDistancePBDForce(rest_length=1.25, max_distance=2.75)


NAMES = ["central", "linear", "drag", "vortex", "wire", "spring", "explosion", "pairwise"]


def _settable_values(force):
    return {k: v["default"] for k, v in force.get_settable_parameters().items()}


@pytest.mark.parametrize("dims", DIMS)
@pytest.mark.parametrize("name", NAMES)
def test_force_round_trip_preserves_parameters(name, dims):
    force = _make_force(name, dims)
    rebuilt = force_from_record(force_to_record(force), dims)
    assert type(rebuilt) is type(force)
    assert _settable_values(rebuilt) == _settable_values(force)


@pytest.mark.parametrize("name", NAMES)
def test_records_hold_plain_python_values(name):
    record = force_to_record(_make_force(name, 2))
    for value in record.params.values():
        assert isinstance(value, (bool, int, float, list))
        assert not isinstance(value, np.generic)


@pytest.mark.parametrize("dims", DIMS)
def test_explosion_elapsed_time_survives(dims):
    force = _make_force("explosion", dims)
    pos = np.zeros((1, dims))
    for _ in range(2):
        force.apply_force(pos, pos, np.ones(1), np.zeros(1, dtype=np.int32), 0.25)
    rebuilt = force_from_record(force_to_record(force), dims)
    assert rebuilt.get_runtime_state() == {"time": 0.5}


def test_forces_without_runtime_state_report_none():
    assert _make_force("drag", 2).get_runtime_state() == {}


def _record(name="drag", dims=2):
    return force_to_record(_make_force(name, dims))


def test_unknown_force_type_rejected():
    record = _record()
    record.type = "NotAForce"
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_missing_parameter_rejected():
    record = _record()
    del record.params["fluid_density"]
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_extra_parameter_rejected():
    record = _record()
    record.params["surprise"] = 1.0
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_non_finite_parameter_rejected():
    record = _record()
    record.params["fluid_density"] = math.nan
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_center_of_wrong_dimension_rejected():
    record = _record("wire", 3)
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_negative_explosion_time_rejected():
    record = _record("explosion")
    record.state = {"time": -1.0}
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_non_finite_explosion_time_rejected():
    record = _record("explosion")
    record.state = {"time": math.inf}
    with pytest.raises(SceneFileError):
        force_from_record(record, 2)


def test_unsupported_force_cannot_be_recorded():
    class Custom(Force):
        @classmethod
        def get_name(cls):
            return "Custom"

    with pytest.raises(ValueError):
        force_to_record(Custom("Custom"))


def test_record_is_a_dataclass_with_expected_fields():
    record = ForceRecord(type="Drag", params={}, state={})
    assert (record.type, record.params, record.state) == ("Drag", {}, {})


def test_scene_package_imports_without_kivy():
    code = (
        "import sys, physics_sim.scene, physics_sim.engines;"
        "sys.exit(1 if 'kivy' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
