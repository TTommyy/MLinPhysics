"""Shared builders for scene tests."""

import numpy as np

from physics_sim.core import ForceRecord, SavedTrailBlock, SavedTrails, SceneData


def make_scene(dims: int, kind: str = "full") -> SceneData:
    """2 balls, 1 rectangle, 1 circle obstacle, a Vortex and an Explosion."""
    ang = (
        np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        if dims == 3
        else np.array([0.1, 0.4])
    )
    orient = ang * 2.0
    rect = {
        "id": np.array(["rect0001"]),
        "position": np.array([[6.0, 4.0, 2.0][:dims]]),
        "width": np.array([2.0]),
        "height": np.array([1.0]),
        "friction": np.array([0.25]),
        "color": np.array([[10, 20, 30]], dtype=np.uint8),
    }
    if dims == 3:
        rect["depth"] = np.array([1.5])
    center = [1.5, 2.5, 3.5][:dims]
    return SceneData(
        kind=kind,
        dimensions=dims,
        bounds=(20.0, 9.5, 7.5)[:dims],
        sim_time=12.25,
        friction_enabled=False,
        saved_at="2026-04-11T12:28:00+02:00",
        author="John Doe",
        order=["ball0002", "rect0001", "ball0001", "circ0001"],
        groups={
            "ball": {
                "id": np.array(["ball0002", "ball0001"]),
                "position": np.array(
                    [[1.0, 2.0, 3.0][:dims], [4.0, 5.0, 6.0][:dims]]
                ),
                "velocity": np.array(
                    [[0.1, 0.2, 0.3][:dims], [-0.1, -0.2, -0.3][:dims]]
                ),
                "radius": np.array([0.2, 0.3]),
                "mass": np.array([1.5, 2.5]),
                "restitution": np.array([0.9, 0.8]),
                "drag": np.array([0.47, 0.5]),
                "friction": np.array([0.55, 0.6]),
                "rotation_enabled": np.array([True, False]),
                "angular_velocity": ang,
                "orientation": orient,
                "color": np.array([[255, 0, 1], [2, 3, 4]], dtype=np.uint8),
            },
            "rect": rect,
            "circle": {
                "id": np.array(["circ0001"]),
                "position": np.array([[8.0, 5.0, 3.0][:dims]]),
                "radius": np.array([0.75]),
                "friction": np.array([0.35]),
                "color": np.array([[40, 50, 60]], dtype=np.uint8),
            },
        },
        forces=[
            ForceRecord(
                type="Vortex",
                params={
                    "center": center,
                    "axis": [0.0, 1.0, 0.0],
                    "strength": 7.5,
                    "falloff": 1.25,
                },
            ),
            ForceRecord(
                type="Explosion",
                params={
                    "center": center,
                    "peak_impulse": 33.0,
                    "duration": 1.5,
                    "falloff": 0.75,
                },
                state={"time": 0.5},
            ),
        ],
    )


def make_trails(dims: int, kind: str = "full") -> SavedTrails:
    """Both balls of ``make_scene`` for 4 steps, then one of them for 2 until the save."""
    rng = np.random.default_rng(5)
    return SavedTrails(
        chosen=["ball0001"],
        blocks=[
            SavedTrailBlock(
                7, ["ball0002", "ball0001"], rng.random((5, 2, dims), dtype=np.float32)
            ),
            SavedTrailBlock(2, ["ball0001"], rng.random((3, 1, dims), dtype=np.float32)),
        ],
        mode="chosen" if kind == "full" else None,
    )
