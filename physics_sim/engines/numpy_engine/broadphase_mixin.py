from __future__ import annotations

from typing import Protocol

import numpy as np
from numba import njit

from .bvh import build_lbvh, enumerate_overlapping_pairs
from .types import EntityType


def _sort_pairs(pairs: np.ndarray) -> np.ndarray:
    if pairs.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)
    if pairs.shape[0] == 1:
        return pairs.astype(np.int32, copy=False)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return pairs[order].astype(np.int32, copy=False)


class BroadphaseMixinAttrs(Protocol):
    _dimensions: int
    _n_entities: int
    _positions: np.ndarray
    _entity_types: np.ndarray
    _dynamic_mask: np.ndarray
    _type_properties: dict[EntityType, dict[str, np.ndarray | list]]
    bounds: tuple[float, ...]


class BroadphaseMixin(BroadphaseMixinAttrs):
    def _compute_aabbs_for_colliders(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self._n_entities
        d = self._positions.shape[1]
        if d not in (2, 3):
            raise ValueError("BVH broadphase supports 2D and 3D simulations only")
        if n == 0:
            return (
                np.empty((0, d), dtype=np.float64),
                np.empty((0, d), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        et = self._entity_types[:n]

        is_ball = et == EntityType.BALL
        is_rect = et == EntityType.RECTANGLE_OBSTACLE
        is_circle = et == EntityType.CIRCLE_OBSTACLE

        collider_mask = is_ball | is_rect | is_circle
        indices = np.where(collider_mask)[0].astype(np.int32)
        if len(indices) == 0:
            return (
                np.empty((0, d), dtype=np.float64),
                np.empty((0, d), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        pos = self._positions[indices]
        aabb_min = np.empty_like(pos)
        aabb_max = np.empty_like(pos)

        if np.any(is_ball):
            ball_local = np.where(is_ball[indices])[0]
            if len(ball_local):
                ball_idx = indices[ball_local]
                r = self._type_properties[EntityType.BALL]["radius"][ball_idx]
                min_b, max_b = _compute_spherical_aabbs(pos[ball_local], r, d)
                aabb_min[ball_local] = min_b
                aabb_max[ball_local] = max_b

        if np.any(is_circle):
            circ_local = np.where(is_circle[indices])[0]
            if len(circ_local):
                circ_idx = indices[circ_local]
                r = self._type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][
                    circ_idx
                ]
                min_c, max_c = _compute_spherical_aabbs(pos[circ_local], r, d)
                aabb_min[circ_local] = min_c
                aabb_max[circ_local] = max_c

        if np.any(is_rect):
            rect_local = np.where(is_rect[indices])[0]
            if len(rect_local):
                rect_idx = indices[rect_local]
                w = self._type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][
                    rect_idx
                ]
                h = self._type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][
                    rect_idx
                ]
                if d == 3:
                    depth_list = self._type_properties[EntityType.RECTANGLE_OBSTACLE][
                        "depth"
                    ]
                    depths = np.array(
                        [float(depth_list[idx]) for idx in rect_idx],
                        dtype=np.float64,
                    )
                else:
                    depths = np.zeros(len(rect_idx), dtype=np.float64)
                min_r, max_r = _compute_box_aabbs(pos[rect_local], w, h, depths, d)
                aabb_min[rect_local] = min_r
                aabb_max[rect_local] = max_r

        return aabb_min, aabb_max, indices

    def _build_bvh_and_pairs(self) -> dict[str, np.ndarray]:
        aabb_min, aabb_max, collider_indices = self._compute_aabbs_for_colliders()
        if aabb_min.shape[0] == 0:
            return {
                "ball_ball": np.empty((0, 2), dtype=np.int32),
                "ball_rect": np.empty((0, 2), dtype=np.int32),
                "ball_circle": np.empty((0, 2), dtype=np.int32),
            }

        d = aabb_min.shape[1]
        bounds_min = np.zeros((d,), dtype=np.float64)
        bounds_max = np.asarray(self.bounds[:d], dtype=np.float64)

        bvh, _ = build_lbvh(aabb_min, aabb_max, bounds_min, bounds_max)
        all_pairs = enumerate_overlapping_pairs(bvh)
        if all_pairs.shape[0] == 0:
            return {
                "ball_ball": np.empty((0, 2), dtype=np.int32),
                "ball_rect": np.empty((0, 2), dtype=np.int32),
                "ball_circle": np.empty((0, 2), dtype=np.int32),
            }

        # Map pairs from collider space back to engine space
        a = collider_indices[all_pairs[:, 0]]
        b = collider_indices[all_pairs[:, 1]]
        engine_pairs = np.stack([a, b], axis=1).astype(np.int32)

        et = self._entity_types
        dyn = self._dynamic_mask

        type_a = et[a]
        type_b = et[b]

        bb_mask = (
            (type_a == EntityType.BALL)
            & (type_b == EntityType.BALL)
            & (dyn[a] | dyn[b])
        )
        if np.any(bb_mask):
            bb_raw = engine_pairs[bb_mask]
            bb_ordered = np.stack(
                [np.minimum(bb_raw[:, 0], bb_raw[:, 1]), np.maximum(bb_raw[:, 0], bb_raw[:, 1])],
                axis=1,
            )
            ball_ball = _sort_pairs(bb_ordered)
        else:
            ball_ball = np.empty((0, 2), dtype=np.int32)

        br_mask1 = (
            (type_a == EntityType.BALL)
            & (type_b == EntityType.RECTANGLE_OBSTACLE)
            & dyn[a]
        )
        br_mask2 = (
            (type_b == EntityType.BALL)
            & (type_a == EntityType.RECTANGLE_OBSTACLE)
            & dyn[b]
        )
        br_pairs = []
        if np.any(br_mask1):
            br_pairs.append(engine_pairs[br_mask1])
        if np.any(br_mask2):
            br_pairs.append(engine_pairs[br_mask2][:, ::-1])
        ball_rect = (
            _sort_pairs(np.concatenate(br_pairs, axis=0))
            if br_pairs
            else np.empty((0, 2), dtype=np.int32)
        )

        bc_mask1 = (
            (type_a == EntityType.BALL)
            & (type_b == EntityType.CIRCLE_OBSTACLE)
            & dyn[a]
        )
        bc_mask2 = (
            (type_b == EntityType.BALL)
            & (type_a == EntityType.CIRCLE_OBSTACLE)
            & dyn[b]
        )
        bc_pairs = []
        if np.any(bc_mask1):
            bc_pairs.append(engine_pairs[bc_mask1])
        if np.any(bc_mask2):
            bc_pairs.append(engine_pairs[bc_mask2][:, ::-1])
        ball_circle = (
            _sort_pairs(np.concatenate(bc_pairs, axis=0))
            if bc_pairs
            else np.empty((0, 2), dtype=np.int32)
        )

        return {
            "ball_ball": ball_ball,
            "ball_rect": ball_rect,
            "ball_circle": ball_circle,
        }

    def _build_non_bvh_pairs(self) -> dict[str, np.ndarray]:
        n = self._n_entities
        if n == 0:
            return {
                "ball_ball": np.empty((0, 2), dtype=np.int32),
                "ball_rect": np.empty((0, 2), dtype=np.int32),
                "ball_circle": np.empty((0, 2), dtype=np.int32),
            }

        et = self._entity_types[:n]
        dyn = self._dynamic_mask[:n]

        all_balls = np.where(et == EntityType.BALL)[0].astype(np.int32)
        dyn_balls = np.where((et == EntityType.BALL) & dyn)[0].astype(np.int32)
        rects = np.where(et == EntityType.RECTANGLE_OBSTACLE)[0].astype(np.int32)
        circles = np.where(et == EntityType.CIRCLE_OBSTACLE)[0].astype(np.int32)

        if len(all_balls) >= 2:
            ii, jj = np.triu_indices(len(all_balls), k=1)
            ba = all_balls[ii]
            bb = all_balls[jj]
            active = dyn[ba] | dyn[bb]
            ball_ball = np.stack([ba[active], bb[active]], axis=1).astype(np.int32)
        else:
            ball_ball = np.empty((0, 2), dtype=np.int32)

        if len(dyn_balls) > 0 and len(rects) > 0:
            bi = np.repeat(dyn_balls, len(rects))
            ri = np.tile(rects, len(dyn_balls))
            ball_rect = np.stack([bi, ri], axis=1).astype(np.int32)
        else:
            ball_rect = np.empty((0, 2), dtype=np.int32)

        if len(dyn_balls) > 0 and len(circles) > 0:
            bi = np.repeat(dyn_balls, len(circles))
            ci = np.tile(circles, len(dyn_balls))
            ball_circle = np.stack([bi, ci], axis=1).astype(np.int32)
        else:
            ball_circle = np.empty((0, 2), dtype=np.int32)

        return {
            "ball_ball": ball_ball,
            "ball_rect": ball_rect,
            "ball_circle": ball_circle,
        }


@njit(cache=True, fastmath=True)
def _compute_spherical_aabbs(
    positions: np.ndarray, radii: np.ndarray, d: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute AABBs for spherical entities (balls, circles/spheres)."""
    n = len(positions)
    aabb_min = np.empty((n, d), dtype=np.float64)
    aabb_max = np.empty((n, d), dtype=np.float64)

    for i in range(n):
        for dim in range(d):
            aabb_min[i, dim] = positions[i, dim] - radii[i]
            aabb_max[i, dim] = positions[i, dim] + radii[i]

    return aabb_min, aabb_max


@njit(cache=True, fastmath=True)
def _compute_box_aabbs(
    positions: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
    depths: np.ndarray,
    d: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute AABBs for rectangular (2D) or axis-aligned box (3D) entities."""
    n = len(positions)
    aabb_min = np.empty((n, d), dtype=np.float64)
    aabb_max = np.empty((n, d), dtype=np.float64)

    for i in range(n):
        half_w = 0.5 * widths[i]
        half_h = 0.5 * heights[i]

        aabb_min[i, 0] = positions[i, 0] - half_w
        aabb_max[i, 0] = positions[i, 0] + half_w

        if d > 1:
            aabb_min[i, 1] = positions[i, 1] - half_h
            aabb_max[i, 1] = positions[i, 1] + half_h

        if d > 2:
            half_d = 0.5 * depths[i]
            aabb_min[i, 2] = positions[i, 2] - half_d
            aabb_max[i, 2] = positions[i, 2] + half_d

    return aabb_min, aabb_max
