"""3D engine behavior tests — black-box, written from instruction.md BEFORE implementation.

This file pins VortexForce (§5.4.6) in BOTH dimensions:
- 2D twins pass against the current engine TODAY (back-compat pins);
- 3D twins are red until the 3D implementation lands (§8).

§5.4.6: F = t̂ · strength / max(|r|^falloff, 1e-12), r = p − c; t = cross(â, r)
in 3D (â = normalized axis; |t| < 1e-10 → F = 0), t = (−r_y, r_x) in 2D
(out-of-plane axis — matches current behavior). axis=None → [0,0,1]; axis must
be length 3 and non-zero → else ValueError.

The spec's concrete cases use c=(0,0,0) with p=(1,0,0) / p=(0,1,0); translated
here to c=(5,5,5) with p=(6,5,5) / p=(5,6,5) — the force is translation-
invariant so every concrete value is unchanged, and the balls stay away from
the boundary planes (a radius-0.5 ball at y=0 or z=0 would trigger the
boundary pass in ANY positive bounds and pollute the measurement).
"""

import numpy as np
import pytest

from physics_sim import Ball, NumpyPhysicsEngine
from physics_sim.forces import VortexForce

BOUNDS_2D = (10.0, 10.0)
BOUNDS_3D = (10.0, 10.0, 10.0)
DT = 0.1
RTOL = 1e-9
ATOL = 1e-12


def _state_of(engine: NumpyPhysicsEngine, entity_id: str) -> dict:
    """Public-API lookup of one dynamic entity's live state."""
    for entry in engine.get_inventory_data():
        if entry["id"] == entity_id:
            return entry
    raise AssertionError(f"entity {entity_id!r} not found in inventory data")


def _make_ball(entity_id: str, position, velocity=None) -> Ball:
    dims = len(position)
    vel = (0.0,) * dims if velocity is None else velocity
    return Ball(
        position=np.asarray(position, dtype=np.float64),
        velocity=np.asarray(vel, dtype=np.float64),
        radius=0.5,
        mass=1.0,
        restitution=1.0,
        entity_id=entity_id,
    )


def test_vortex_tangential_force_axis_z_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(VortexForce(center=(5.0, 5.0), strength=10.0, falloff=1.0))
    engine.add_entity(_make_ball("b", position=(6.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    assert len(state["applied_forces"]) == 1, state["applied_forces"]
    vortex = state["applied_forces"][0]
    assert vortex["name"] == "Vortex"
    # t = (−r_y, r_x) = (0, 1); |F| = strength / r^falloff = 10.
    np.testing.assert_allclose(vortex["vector"], (0.0, 10.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(vortex["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
    # m=1: semi-implicit Euler v1 = a*dt = (0,1), p1 = (6, 5.1).
    np.testing.assert_allclose(state["velocity"], (0.0, 1.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (6.0, 5.1), rtol=RTOL, atol=ATOL)


def test_vortex_tangential_force_axis_z_3d() -> None:
    """Spec concrete case 1, translated to c=(5,5,5); red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        VortexForce(
            center=(5.0, 5.0, 5.0), strength=10.0, falloff=1.0, axis=[0.0, 0.0, 1.0]
        )
    )
    engine.add_entity(_make_ball("b", position=(6.0, 5.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    vortex = state["applied_forces"][0]
    assert vortex["name"] == "Vortex"
    # cross((0,0,1), (1,0,0)) = (0,1,0); |F| = 10/1 = 10.
    np.testing.assert_allclose(vortex["vector"], (0.0, 10.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(vortex["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (0.0, 1.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (6.0, 5.1, 5.0), rtol=RTOL, atol=ATOL)


def test_vortex_tangential_force_axis_x_3d() -> None:
    """Spec concrete case 2, translated to c=(5,5,5); red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        VortexForce(
            center=(5.0, 5.0, 5.0), strength=10.0, falloff=1.0, axis=[1.0, 0.0, 0.0]
        )
    )
    engine.add_entity(_make_ball("b", position=(5.0, 6.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    vortex = state["applied_forces"][0]
    assert vortex["name"] == "Vortex"
    # cross((1,0,0), (0,1,0)) = (0,0,1); |F| = 10/1 = 10.
    np.testing.assert_allclose(vortex["vector"], (0.0, 0.0, 10.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(vortex["magnitude"], 10.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (0.0, 0.0, 1.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (5.0, 6.0, 5.1), rtol=RTOL, atol=ATOL)


def test_vortex_default_axis_is_z_3d() -> None:
    """axis=None resolves to [0,0,1] — identical to the explicit axis; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(VortexForce(center=(5.0, 5.0, 5.0), strength=10.0, falloff=1.0))
    engine.add_entity(_make_ball("b", position=(6.0, 5.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    vortex = state["applied_forces"][0]
    np.testing.assert_allclose(vortex["vector"], (0.0, 10.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["velocity"], (0.0, 1.0, 0.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (6.0, 5.1, 5.0), rtol=RTOL, atol=ATOL)


def test_vortex_falloff_divides_by_r_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    engine.add_force(VortexForce(center=(5.0, 5.0), strength=10.0, falloff=1.0))
    engine.add_entity(_make_ball("b", position=(7.0, 5.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    # r=2: |F| = strength / r = 5, still tangential.
    np.testing.assert_allclose(
        state["applied_forces"][0]["vector"], (0.0, 5.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(state["velocity"], (0.0, 0.5), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (7.0, 5.05), rtol=RTOL, atol=ATOL)

    # falloff=0 → divisor 1: full strength at any radius.
    flat = NumpyPhysicsEngine(bounds=BOUNDS_2D)
    flat.add_force(VortexForce(center=(5.0, 5.0), strength=10.0, falloff=0.0))
    flat.add_entity(_make_ball("b", position=(7.0, 5.0)))

    flat.step(DT)

    state = _state_of(flat, "b")
    np.testing.assert_allclose(
        state["applied_forces"][0]["vector"], (0.0, 10.0), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(state["velocity"], (0.0, 1.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(state["position"], (7.0, 5.1), rtol=RTOL, atol=ATOL)


def test_vortex_ball_on_axis_feels_zero_force_3d() -> None:
    """cross(a, r) = 0 on the axis → F exactly zero, ball at rest never moves; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(
        VortexForce(
            center=(5.0, 5.0, 5.0), strength=10.0, falloff=1.0, axis=[0.0, 0.0, 1.0]
        )
    )
    engine.add_entity(_make_ball("b", position=(5.0, 5.0, 7.0)))

    engine.step(DT)

    state = _state_of(engine, "b")
    vortex = state["applied_forces"][0]
    assert vortex["name"] == "Vortex"
    np.testing.assert_array_equal(np.asarray(vortex["vector"]), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(state["velocity"]), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(state["position"]), [5.0, 5.0, 7.0])


@pytest.mark.parametrize("axis", [(0.0, 1.0), (0.0, 0.0, 0.0)])
def test_vortex_rejects_invalid_axis(axis) -> None:
    """§5.4.6: axis must be length 3 and non-zero — ValueError otherwise."""
    with pytest.raises(ValueError):
        VortexForce(center=(5.0, 5.0, 5.0), strength=10.0, falloff=1.0, axis=axis)


def test_vortex_default_2d_center_fails_fast_on_3d_engine() -> None:
    """§5.4.0: default 2D center [10,5] accepted by add_force; the first step() raises."""
    engine = NumpyPhysicsEngine(bounds=BOUNDS_3D)
    engine.add_force(VortexForce())
    engine.add_entity(_make_ball("b", position=(5.0, 5.0, 5.0)))

    with pytest.raises(ValueError):
        engine.step(DT)
