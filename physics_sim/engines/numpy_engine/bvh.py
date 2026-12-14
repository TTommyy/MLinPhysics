from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numba import njit

logger = logging.getLogger(__name__)


@dataclass
class LBVH:
    left: np.ndarray
    right: np.ndarray
    parent: np.ndarray
    node_min: np.ndarray
    node_max: np.ndarray
    leaf_index: np.ndarray
    root: int


@njit(cache=True)
def _clz32(x: int) -> int:
    """Count leading zeros in a 32-bit integer (Numba-compatible)."""
    if x <= 0:
        return 32

    n = 0
    if x <= 0x0000FFFF:
        n += 16
        x <<= 16
    if x <= 0x00FFFFFF:
        n += 8
        x <<= 8
    if x <= 0x0FFFFFFF:
        n += 4
        x <<= 4
    if x <= 0x3FFFFFFF:
        n += 2
        x <<= 2
    if x <= 0x7FFFFFFF:
        n += 1

    return n


@njit(cache=True)
def _lcp(i: int, j: int, morton: np.ndarray, n: int) -> int:
    if j < 0 or j >= n:
        return -1
    a = int(morton[i])
    b = int(morton[j])
    if a == b:
        return 32 + _clz32(i ^ j)
    return _clz32(a ^ b)


@njit(cache=True, fastmath=True)
def _expand_bits_2d(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint32)
    x = (x | (x << np.uint32(8))) & np.uint32(0x00FF00FF)
    x = (x | (x << np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = (x | (x << np.uint32(2))) & np.uint32(0x33333333)
    x = (x | (x << np.uint32(1))) & np.uint32(0x55555555)
    return x


@njit(cache=True, fastmath=True)
def _expand_bits_3d(v: np.ndarray) -> np.ndarray:
    # Interleave 10-bit integers into 30-bit positions (0, 3, 6, ..., 27)
    x = v.astype(np.uint32) & np.uint32(0x000003FF)
    x = (x | (x << np.uint32(16))) & np.uint32(0x030000FF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x | (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x | (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


@njit(cache=True, fastmath=True)
def _morton2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xx = _expand_bits_2d(x)
    yy = _expand_bits_2d(y) << np.uint32(1)
    return xx | yy


@njit(cache=True, fastmath=True)
def _morton3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    xx = _expand_bits_3d(x)
    yy = _expand_bits_3d(y) << np.uint32(1)
    zz = _expand_bits_3d(z) << np.uint32(2)
    return xx | yy | zz


@njit(cache=True, fastmath=True)
def _quantize01(vals: np.ndarray) -> np.ndarray:
    clipped = np.clip(vals, 0.0, 1.0)
    scaled = clipped * 1023.0
    floored = np.floor(scaled)
    return floored.astype(np.int32)


@njit(cache=True, fastmath=True)
def _compute_morton_codes_2d_kernel(
    centers: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray
) -> np.ndarray:
    size = np.maximum(bounds_max - bounds_min, 1e-12)
    norm = (centers - bounds_min) / size
    qx = _quantize01(norm[:, 0])
    qy = _quantize01(norm[:, 1])
    return _morton2d(qx, qy).astype(np.uint32)


@njit(cache=True, fastmath=True)
def _compute_morton_codes_3d_kernel(
    centers: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray
) -> np.ndarray:
    size = np.maximum(bounds_max - bounds_min, 1e-12)
    norm = (centers - bounds_min) / size
    qx = _quantize01(norm[:, 0])
    qy = _quantize01(norm[:, 1])
    qz = _quantize01(norm[:, 2])
    return _morton3d(qx, qy, qz).astype(np.uint32)


def _compute_morton_codes(
    centers: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray
) -> np.ndarray:
    if centers.ndim != 2 or centers.shape[1] not in (2, 3):
        raise ValueError("BVH Morton encoding supports 2D and 3D centers only")
    if centers.shape[1] == 2:
        return _compute_morton_codes_2d_kernel(centers, bounds_min, bounds_max)
    return _compute_morton_codes_3d_kernel(centers, bounds_min, bounds_max)


@njit(cache=True)
def _find_split(first: int, last: int, morton: np.ndarray) -> int:
    first_code = int(morton[first])
    last_code = int(morton[last])

    if first_code == last_code:
        return (first + last) >> 1

    common_prefix = _clz32(first_code ^ last_code)

    split = first
    step = last - first

    while step > 1:
        step = (step + 1) >> 1
        new_split = split + step
        if new_split < last:
            split_code = int(morton[new_split])
            prefix = _clz32(first_code ^ split_code)
            if prefix > common_prefix:
                split = new_split
    return split


@njit(cache=True)
def _build_internal_nodes_kernel(
    morton: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    parent: np.ndarray,
    node_min: np.ndarray,
    node_max: np.ndarray,
) -> None:
    """Fill in the internal nodes of a BVH whose leaves are already set.

    Internal nodes are numbered in post-order. A range of k leaves always has k - 1
    internal nodes, so each node's number is known before its subtree is built.
    """
    n = morton.shape[0]
    d = node_min.shape[1]

    # Each entry is (first leaf, last leaf, internal nodes numbered before this range).
    # Pending ranges are disjoint, so there are never more than n of them.
    stack = np.empty((n, 3), dtype=np.int64)
    stack[0, 0] = 0
    stack[0, 1] = n - 1
    stack[0, 2] = 0
    stack_size = 1

    while stack_size > 0:
        stack_size -= 1
        first = stack[stack_size, 0]
        last = stack[stack_size, 1]
        offset = stack[stack_size, 2]

        node = n + offset + (last - first) - 1
        split = _find_split(first, last, morton)
        right_offset = offset + (split - first)

        if split == first:
            left_node = first
        else:
            left_node = n + right_offset - 1
            stack[stack_size, 0] = first
            stack[stack_size, 1] = split
            stack[stack_size, 2] = offset
            stack_size += 1

        if split + 1 == last:
            right_node = last
        else:
            right_node = node - 1
            stack[stack_size, 0] = split + 1
            stack[stack_size, 1] = last
            stack[stack_size, 2] = right_offset
            stack_size += 1

        left[node] = left_node
        right[node] = right_node
        parent[left_node] = node
        parent[right_node] = node

    # Post-order puts children before parents, so one forward pass is enough.
    for node in range(n, 2 * n - 1):
        a = left[node]
        b = right[node]
        for k in range(d):
            node_min[node, k] = np.minimum(node_min[a, k], node_min[b, k])
            node_max[node, k] = np.maximum(node_max[a, k], node_max[b, k])


def build_lbvh(
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> tuple[LBVH, np.ndarray]:
    """Build a Linear BVH from 2D or 3D leaf AABBs."""
    if aabb_min.ndim != 2 or aabb_min.shape[1] not in (2, 3):
        raise ValueError("LBVH supports 2D and 3D AABBs only")
    n, d = aabb_min.shape

    if n == 0:
        empty = np.empty((0,), dtype=np.int32)
        zeros_d = np.empty((0, d), dtype=np.float64)
        return LBVH(empty, empty, empty, zeros_d, zeros_d, empty, -1), empty

    centers = 0.5 * (aabb_min + aabb_max)
    morton_unsorted = _compute_morton_codes(centers, bounds_min[:d], bounds_max[:d])
    order = np.argsort(morton_unsorted, kind="mergesort")

    m = 2 * n - 1
    left = np.full(m, -1, dtype=np.int32)
    right = np.full(m, -1, dtype=np.int32)
    parent = np.full(m, -1, dtype=np.int32)
    leaf_index = np.full(m, -1, dtype=np.int32)
    node_min = np.empty((m, d), dtype=np.float64)
    node_max = np.empty((m, d), dtype=np.float64)

    leaf_index[:n] = order
    node_min[:n] = aabb_min[order]
    node_max[:n] = aabb_max[order]

    if n > 1:
        _build_internal_nodes_kernel(
            morton_unsorted[order], left, right, parent, node_min, node_max
        )

    # The root is numbered last; with a single leaf that leaf is the root.
    bvh = LBVH(left, right, parent, node_min, node_max, leaf_index, m - 1)
    return bvh, order.astype(np.int32)


@njit(inline="always")
def _aabb_intersect(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray
) -> bool:
    for k in range(min_a.shape[0]):
        if min_a[k] > max_b[k] or max_a[k] < min_b[k]:
            return False
    return True


@njit(cache=True)
def _enumerate_overlapping_pairs_kernel(
    left: np.ndarray,
    right: np.ndarray,
    leaf_index: np.ndarray,
    node_min: np.ndarray,
    node_max: np.ndarray,
    volumes: np.ndarray,
    n_leaves: int,
) -> np.ndarray:
    """Numba-optimized core traversal kernel for BVH overlap enumeration."""
    max_stack_size = max(64, n_leaves * 16)
    # A starting size only: the buffer doubles below when it fills up.
    initial_pairs = max(64, n_leaves * 8)

    stack = np.empty((max_stack_size, 2), dtype=np.int32)
    pairs = np.empty((initial_pairs, 2), dtype=np.int32)

    stack_size = 0
    pairs_size = 0

    for i in range(n_leaves, 2 * n_leaves - 1):
        left_child = left[i]
        right_child = right[i]

        if left_child != -1 and right_child != -1:
            if _aabb_intersect(
                node_min[left_child],
                node_max[left_child],
                node_min[right_child],
                node_max[right_child],
            ):
                stack[stack_size, 0] = left_child
                stack[stack_size, 1] = right_child
                stack_size += 1

    leaf_cut = n_leaves

    while stack_size > 0:
        stack_size -= 1
        a = stack[stack_size, 0]
        b = stack[stack_size, 1]

        if not _aabb_intersect(node_min[a], node_max[a], node_min[b], node_max[b]):
            continue

        a_is_leaf = a < leaf_cut
        b_is_leaf = b < leaf_cut

        if a_is_leaf and b_is_leaf:
            ia = leaf_index[a]
            ib = leaf_index[b]

            if ia != ib:
                if pairs_size >= pairs.shape[0]:
                    new_pairs = np.empty((pairs.shape[0] * 2, 2), dtype=np.int32)
                    new_pairs[:pairs_size] = pairs[:pairs_size]
                    pairs = new_pairs
                if ia < ib:
                    pairs[pairs_size, 0] = ia
                    pairs[pairs_size, 1] = ib
                else:
                    pairs[pairs_size, 0] = ib
                    pairs[pairs_size, 1] = ia
                pairs_size += 1
            continue

        if stack_size + 2 >= stack.shape[0]:
            new_stack = np.empty((stack.shape[0] * 2, 2), dtype=np.int32)
            new_stack[:stack_size] = stack[:stack_size]
            stack = new_stack

        if (not a_is_leaf) and (b_is_leaf or volumes[a] >= volumes[b]):
            stack[stack_size, 0] = left[a]
            stack[stack_size, 1] = b
            stack_size += 1
            stack[stack_size, 0] = right[a]
            stack[stack_size, 1] = b
            stack_size += 1
        else:
            stack[stack_size, 0] = a
            stack[stack_size, 1] = left[b]
            stack_size += 1
            stack[stack_size, 0] = a
            stack[stack_size, 1] = right[b]
            stack_size += 1

    return pairs[:pairs_size]


def enumerate_overlapping_pairs(bvh: LBVH) -> np.ndarray:
    """Find every pair of overlapping leaves, each reported once as ``(i, j)``, i < j.

    Two leaves are only ever compared below their lowest common ancestor, and each
    step down splits the candidates into disjoint sets, so no pair is found twice.
    """
    n_leaves = (len(bvh.leaf_index) + 1) // 2
    if bvh.root < 0 or n_leaves < 2:
        return np.empty((0, 2), dtype=np.int32)

    volumes = np.prod(np.maximum(bvh.node_max - bvh.node_min, 0.0), axis=1)
    return _enumerate_overlapping_pairs_kernel(
        bvh.left,
        bvh.right,
        bvh.leaf_index,
        bvh.node_min,
        bvh.node_max,
        volumes,
        n_leaves,
    )
