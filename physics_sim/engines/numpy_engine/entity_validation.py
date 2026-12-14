import math

from physics_sim.core import Entity
from physics_sim.core.validation import (
    is_bool_like,
    validate_angular_value,
    validate_finite_scalar,
    validate_positive_finite,
    validate_vector,
)
from physics_sim.entities import Ball, CircleObstacle, RectangleObstacle

from .types import ENTITY_CLASS_TO_TYPE, EntityType


def validate_entity(
    entity: Entity, dimensions: int
) -> tuple[EntityType, dict[str, object]]:
    """The entity's type and checked values. Raises ``ValueError`` if one is invalid."""
    if entity is None:
        raise ValueError("Entity must not be None")
    etype = ENTITY_CLASS_TO_TYPE.get(type(entity))
    if etype is None:
        raise ValueError(f"Unsupported entity type: {type(entity)}")

    d = dimensions
    pos = validate_vector(
        getattr(entity, "position", None), expected_dims=(d,), name="position"
    )

    if etype == EntityType.BALL:
        assert isinstance(entity, Ball)
        vel = validate_vector(entity.velocity, expected_dims=(d,), name="velocity")
        rad = validate_positive_finite(entity.radius, name="radius")
        mass = validate_positive_finite(entity.mass, name="mass")
        rest = validate_finite_scalar(entity.restitution, name="restitution")
        drag = validate_finite_scalar(entity.drag_coefficient, name="drag_coefficient")
        fric = validate_finite_scalar(
            entity.friction_coefficient, name="friction_coefficient"
        )
        if not is_bool_like(entity.enable_rotation):
            raise ValueError(
                f"enable_rotation must be a bool, got {entity.enable_rotation!r}"
            )
        ang_vel = validate_angular_value(
            entity.angular_velocity, dimensions=d, name="angular_velocity"
        )
        orient = validate_angular_value(
            entity.orientation, dimensions=d, name="orientation"
        )
        return etype, {
            "position": pos,
            "velocity": vel,
            "radius": rad,
            "mass": mass,
            "restitution": rest,
            "drag_coefficient": drag,
            "cross_sectional_area": math.pi * (rad**2),
            "friction_coefficient": fric,
            "color": entity.color,
            "enable_rotation": bool(entity.enable_rotation),
            "angular_velocity": ang_vel,
            "orientation": orient,
        }

    if etype == EntityType.RECTANGLE_OBSTACLE:
        assert isinstance(entity, RectangleObstacle)
        width = validate_positive_finite(entity.width, name="width")
        height = validate_positive_finite(entity.height, name="height")
        fric = validate_finite_scalar(
            entity.friction_coefficient, name="friction_coefficient"
        )
        raw_depth = getattr(entity, "depth", None)
        if d == 2:
            if raw_depth is not None:
                raise ValueError("2D RectangleObstacle cannot have depth")
            depth_val: float | None = None
        else:
            depth_val = validate_positive_finite(raw_depth, name="depth")
        return etype, {
            "position": pos,
            "width": width,
            "height": height,
            "depth": depth_val,
            "friction_coefficient": fric,
            "color": entity.color,
        }

    assert isinstance(entity, CircleObstacle)
    rad = validate_positive_finite(entity.radius, name="radius")
    fric = validate_finite_scalar(
        entity.friction_coefficient, name="friction_coefficient"
    )
    return etype, {
        "position": pos,
        "radius": rad,
        "friction_coefficient": fric,
        "color": entity.color,
    }
