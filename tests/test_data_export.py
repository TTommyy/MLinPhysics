"""

This file pins the DATA EXPORT APIs in BOTH dimensions:
- 2D twins pass against the current engine TODAY (back-compat pins);
- 3D twins are red until the 3D implementation lands.

APIs covered: get_render_data(), get_inventory_data(), get_entity_counts_by_type(),
get_forces_render_data(sample_points). State is read ONLY through these public
APIs — no engine internals.

Shared world (one dt=0.1 step with default LinearGravityForce, so exported data
must reflect LIVE post-step state; the default gravity direction is (0,-9.81) in
2D and (0,0,-9.81) in 3D):
    CircleObstacle  "c1"  r=1.0        at (7,7[,7])
    RectangleObst.  "r1"  w=2, h=1[, d=1.5]  at (5,5[,5])
    Ball            "b1"  r=0.5, m=2, e=0.8  at (2,3[,4]), v=(0.5,-1[,0.25])
After the step: v'=(0.5,-1.981[,0.25,-0.981]... i.e. +g*dt on the gravity axis),
p'=(2.05, 2.8019[, 2.9, 3.9019]), applied force vector = m*g = 19.62 on the
gravity axis.

get_forces_render_data contract (§5.8): (N,d) points -> {"vector_field": (N,d)
float64 sum over forces (mocked all-dynamic batch, dt=0, masses 1), "overlays":
[]}; empty/None input -> zeros((0, d)) + []. Wrong-width points raise ValueError
 — pinned here on the 3D engine; per the validation is dimension-general,
so 2D engines raise on width-3 input too once implemented (a deliberate new
validation — today a 2D engine silently returns zeros, verified by probe).
"""

import numpy as np
import pytest

from physics_sim import (
    Ball,
    CircleObstacle,
    LinearGravityForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
)

DT = 0.1
RTOL = 1e-9
ATOL = 1e-12


def _build_world_2d() -> NumpyPhysicsEngine:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_entity(CircleObstacle(position=(7.0, 7.0), radius=1.0, entity_id="c1"))
    engine.add_entity(
        RectangleObstacle(position=(5.0, 5.0), width=2.0, height=1.0, entity_id="r1")
    )
    engine.add_entity(
        Ball(
            position=np.array([2.0, 3.0]),
            velocity=np.array([0.5, -1.0]),
            radius=0.5,
            mass=2.0,
            restitution=0.8,
            entity_id="b1",
        )
    )
    engine.add_force(LinearGravityForce())
    engine.step(DT)
    return engine


def _build_world_3d() -> NumpyPhysicsEngine:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    engine.add_entity(CircleObstacle(position=(7.0, 7.0, 7.0), radius=1.0, entity_id="c1"))
    engine.add_entity(
        RectangleObstacle(
            position=(5.0, 5.0, 5.0), width=2.0, height=1.0, depth=1.5, entity_id="r1"
        )
    )
    engine.add_entity(
        Ball(
            position=np.array([2.0, 3.0, 4.0]),
            velocity=np.array([0.5, -1.0, 0.25]),
            radius=0.5,
            mass=2.0,
            restitution=0.8,
            entity_id="b1",
        )
    )
    engine.add_force(LinearGravityForce())
    engine.step(DT)
    return engine


# Expected post-step ball state: semi-implicit Euler with default gravity.
V2D = np.array([0.5, -1.981])
P2D = np.array([2.05, 2.8019])
V3D = np.array([0.5, -1.0, -0.731])
P3D = np.array([2.05, 2.9, 3.9269])


def test_render_data_reflects_world_2d() -> None:
    engine = _build_world_2d()
    data = engine.get_render_data()

    # One dict per entity in storage (add) order.
    assert [d["id"] for d in data] == ["c1", "r1", "b1"]
    by_id = {d["id"]: d for d in data}
    c, r, b = by_id["c1"], by_id["r1"], by_id["b1"]

    # Exact key sets per type; 2D render types unchanged.
    assert set(c.keys()) == {"id", "type", "position", "render_type", "radius", "color"}
    assert set(r.keys()) == {"id", "type", "position", "render_type", "width", "height", "color"}
    assert set(b.keys()) == {
        "id", "type", "position", "render_type", "radius", "color",
        "enable_rotation", "angular_velocity", "orientation",
    }
    assert (c["type"], c["render_type"]) == ("CIRCLE_OBSTACLE", "circle_static")
    assert (r["type"], r["render_type"]) == ("RECTANGLE_OBSTACLE", "rectangle")
    assert (b["type"], b["render_type"]) == ("BALL", "circle")

    # Positions are d-tuples of live state (ball moved during the step).
    assert isinstance(c["position"], tuple) and len(c["position"]) == 2
    np.testing.assert_allclose(c["position"], (7.0, 7.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(r["position"], (5.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b["position"], P2D, rtol=RTOL, atol=ATOL)

    assert c["radius"] == 1.0 and c["color"] == (100, 100, 100)
    assert (r["width"], r["height"]) == (2.0, 1.0) and r["color"] == (100, 100, 100)
    assert b["radius"] == 0.5 and b["color"] == (255, 0, 0)

    # Counts are keyed by EntityType names and cover static entities too.
    assert engine.get_entity_counts_by_type() == {
        "BALL": 1,
        "RECTANGLE_OBSTACLE": 1,
        "CIRCLE_OBSTACLE": 1,
    }


def test_render_data_reflects_world_3d() -> None:
    """3D twin — 'sphere'/'box'(+depth)/'sphere_static', d-tuple positions; red until 3D lands."""
    engine = _build_world_3d()
    data = engine.get_render_data()

    assert [d["id"] for d in data] == ["c1", "r1", "b1"]
    by_id = {d["id"]: d for d in data}
    c, r, b = by_id["c1"], by_id["r1"], by_id["b1"]

    # 3D render types (D7); box gains the depth key.
    assert set(c.keys()) == {"id", "type", "position", "render_type", "radius", "color"}
    assert set(r.keys()) == {
        "id", "type", "position", "render_type", "width", "height", "depth", "color",
    }
    assert set(b.keys()) == {
        "id", "type", "position", "render_type", "radius", "color",
        "enable_rotation", "angular_velocity", "orientation",
    }
    assert (c["type"], c["render_type"]) == ("CIRCLE_OBSTACLE", "sphere_static")
    assert (r["type"], r["render_type"]) == ("RECTANGLE_OBSTACLE", "box")
    assert (b["type"], b["render_type"]) == ("BALL", "sphere")
    assert isinstance(c["position"], tuple) and len(c["position"]) == 3
    np.testing.assert_allclose(c["position"], (7.0, 7.0, 7.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(r["position"], (5.0, 5.0, 5.0), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b["position"], P3D, rtol=RTOL, atol=ATOL)

    assert c["radius"] == 1.0 and c["color"] == (100, 100, 100)
    assert (r["width"], r["height"], r["depth"]) == (2.0, 1.0, 1.5)
    assert r["color"] == (100, 100, 100)
    assert b["radius"] == 0.5 and b["color"] == (255, 0, 0)

    assert engine.get_entity_counts_by_type() == {
        "BALL": 1,
        "RECTANGLE_OBSTACLE": 1,
        "CIRCLE_OBSTACLE": 1,
    }


def test_inventory_data_dynamic_only_2d() -> None:
    engine = _build_world_2d()
    entries = engine.get_inventory_data()

    # Dynamic entities only — obstacles are excluded.
    assert len(entries) == 1
    e = entries[0]
    assert set(e.keys()) == {
        "id", "type", "mass", "position", "velocity", "speed",
        "acceleration", "applied_forces", "radius", "restitution",
        "enable_rotation", "angular_velocity", "orientation",
    }
    assert (e["id"], e["type"]) == ("b1", "BALL")
    assert e["mass"] == 2.0
    assert e["radius"] == 0.5
    assert e["restitution"] == 0.8

    # d-tuples of live post-step state.
    assert isinstance(e["position"], tuple) and len(e["position"]) == 2
    np.testing.assert_allclose(e["position"], P2D, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["velocity"], V2D, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["speed"], np.linalg.norm(V2D), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["acceleration"], (0.0, -9.81), rtol=RTOL, atol=ATOL)

    # applied_forces: one entry per active force; vector is the force (m*g), not g.
    assert len(e["applied_forces"]) == 1
    f = e["applied_forces"][0]
    assert set(f.keys()) == {"name", "vector", "magnitude"}
    assert f["name"] == "LinearGravityForce"
    np.testing.assert_allclose(f["vector"], (0.0, -19.62), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(f["magnitude"], 19.62, rtol=RTOL, atol=ATOL)


def test_inventory_data_dynamic_only_3d() -> None:
    """3D twin — 3-tuples everywhere incl. applied force vector; red until 3D lands."""
    engine = _build_world_3d()
    entries = engine.get_inventory_data()

    assert len(entries) == 1
    e = entries[0]
    assert set(e.keys()) == {
        "id", "type", "mass", "position", "velocity", "speed",
        "acceleration", "applied_forces", "radius", "restitution",
        "enable_rotation", "angular_velocity", "orientation",
    }
    assert (e["id"], e["type"]) == ("b1", "BALL")
    assert e["mass"] == 2.0
    assert e["radius"] == 0.5
    assert e["restitution"] == 0.8

    assert isinstance(e["position"], tuple) and len(e["position"]) == 3
    np.testing.assert_allclose(e["position"], P3D, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["velocity"], V3D, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["speed"], np.linalg.norm(V3D), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(e["acceleration"], (0.0, 0.0, -9.81), rtol=RTOL, atol=ATOL)

    assert len(e["applied_forces"]) == 1
    f = e["applied_forces"][0]
    assert set(f.keys()) == {"name", "vector", "magnitude"}
    assert f["name"] == "LinearGravityForce"
    np.testing.assert_allclose(f["vector"], (0.0, 0.0, -19.62), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(f["magnitude"], 19.62, rtol=RTOL, atol=ATOL)


def test_forces_render_data_2d() -> None:
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0))
    engine.add_force(LinearGravityForce())

    points = np.array([[2.0, 3.0], [5.0, 5.0], [0.0, 0.0]])
    out = engine.get_forces_render_data(points)

    # Mocked batch has masses 1: per-point force is exactly 1*g per row.
    field = out["vector_field"]
    assert field.shape == (3, 2)
    assert field.dtype == np.float64
    np.testing.assert_allclose(
        field, np.array([[0.0, -9.81]] * 3), rtol=RTOL, atol=ATOL
    )
    assert out["overlays"] == []

    # Empty and None input: zeros((0, d)) and no overlays.
    empty = engine.get_forces_render_data(np.empty((0, 2)))
    assert empty["vector_field"].shape == (0, 2)
    assert empty["overlays"] == []
    none_out = engine.get_forces_render_data(None)
    assert none_out["vector_field"].shape == (0, 2)
    assert none_out["overlays"] == []


def test_forces_render_data_3d() -> None:
    """3D twin — (N,3) in, (N,3) out with default 3D gravity; red until 3D lands."""
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    engine.add_force(LinearGravityForce())

    points = np.array([[2.0, 3.0, 4.0], [5.0, 5.0, 5.0]])
    out = engine.get_forces_render_data(points)

    field = out["vector_field"]
    assert field.shape == (2, 3)
    assert field.dtype == np.float64
    np.testing.assert_allclose(
        field, np.array([[0.0, 0.0, -9.81]] * 2), rtol=RTOL, atol=ATOL
    )
    assert out["overlays"] == []

    empty = engine.get_forces_render_data(np.empty((0, 3)))
    assert empty["vector_field"].shape == (0, 3)
    assert empty["overlays"] == []


def test_forces_render_data_wrong_width_raises_3d() -> None:
    """sample_points width must equal engine.dimensions — ValueError otherwise.

    Pinned on the 3D engine (passing width-2 points). Today the 3D engine
    silently accepts them; per the validation is dimension-general, so a 2D
    engine will also raise on width-3 input once implemented (new validation).
    """
    engine = NumpyPhysicsEngine(bounds=(10.0, 10.0, 10.0))
    with pytest.raises(ValueError):
        engine.get_forces_render_data(np.array([[5.0, 5.0]]))


def _assert_plain_python(value) -> None:
    """Fail on NumPy scalars and arrays, which are slow to draw and can alias state."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_plain_python(item)
        return
    assert type(value) in (str, float, int, bool), type(value)


@pytest.mark.parametrize("dims", [2, 3])
def test_exports_keep_engine_order_with_mixed_types(dims: int) -> None:
    """Removal moves the last entity into the gap, so the types end up interleaved."""
    engine = NumpyPhysicsEngine(bounds=(20.0,) * dims)
    depth = {"depth": 1.5} if dims == 3 else {}

    def at(x: float) -> np.ndarray:
        return np.array([x, 5.0, 6.0][:dims])

    engine.add_entity(
        RectangleObstacle(position=at(1.0), width=2.0, height=1.0, entity_id="r1", **depth)
    )
    for i in range(3):
        engine.add_entity(
            Ball(at(4.0 + 2 * i), at(0.5), radius=0.1 * (i + 1), mass=i + 1.0, entity_id=f"b{i}")
        )
    engine.add_entity(CircleObstacle(position=at(12.0), radius=0.7, entity_id="c1"))
    engine.add_force(LinearGravityForce())
    engine.step(1e-3)
    engine.remove_entity("b0")

    render = engine.get_render_data()
    scene = engine.get_scene_inventory_data()
    inventory = engine.get_inventory_data()
    assert [d["id"] for d in render] == ["r1", "c1", "b1", "b2"]
    assert [d["id"] for d in scene] == ["r1", "c1", "b1", "b2"]
    assert [d["id"] for d in inventory] == ["b1", "b2"]
    assert [d.get("radius") for d in render] == [None, 0.7, 0.2, pytest.approx(0.3)]
    assert [d["mass"] for d in inventory] == [2.0, 3.0]
    assert [d["applied_forces"][0]["magnitude"] for d in inventory] == pytest.approx(
        [2 * 9.81, 3 * 9.81]
    )
    # Types are listed in the order they first appear in the engine.
    assert list(engine.get_entity_counts_by_type().items()) == [
        ("RECTANGLE_OBSTACLE", 1),
        ("CIRCLE_OBSTACLE", 1),
        ("BALL", 2),
    ]
    for exported in (render, scene, inventory, engine.get_entity_counts_by_type()):
        _assert_plain_python(exported)
