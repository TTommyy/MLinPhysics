"""Convert forces to and from their stored form."""

import numpy as np

from physics_sim.core import Force
from physics_sim.forces import get_supported_forces

from .model import ForceRecord, SceneFileError


def _registry() -> dict[str, type[Force]]:
    return {cls.get_name(): cls for cls in get_supported_forces()}


def force_to_record(force: Force) -> ForceRecord:
    name = type(force).get_name()
    if _registry().get(name) is not type(force):
        raise ValueError(f"Force type {name!r} can't be saved to a scene file")
    params = {
        key: np.asarray(meta["default"]).tolist()
        for key, meta in force.get_settable_parameters().items()
    }
    return ForceRecord(type=name, params=params, state=dict(force.get_runtime_state()))


def force_from_record(record: ForceRecord, dimensions: int) -> Force:
    force_class = _registry().get(record.type)
    if force_class is None:
        raise SceneFileError(f"Unknown force type: {record.type!r}")
    try:
        force = force_class()
        expected = set(force.get_settable_parameters())
        if set(record.params) != expected:
            raise SceneFileError(
                f"Force {record.type} has parameters {sorted(record.params)}, "
                f"expected {sorted(expected)}"
            )
        if not force.update_parameters(dict(record.params)):
            raise SceneFileError(f"Force {record.type} has invalid parameters")
        force.set_runtime_state(dict(record.state))
        force.validate_for_dimensions(dimensions)
    except (ValueError, TypeError) as exc:
        raise SceneFileError(f"Force {record.type} is invalid: {exc}") from exc
    return force
