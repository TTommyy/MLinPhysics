"""The BVH must be a valid tree and find exactly the overlapping pairs."""

from __future__ import annotations

import numpy as np
import pytest

from physics_sim.engines.numpy_engine import bvh

BOUNDS = 10.0


def _centers(layout: str, n: int, d: int) -> np.ndarray:
    rng = np.random.default_rng(n * 10 + d)
    if layout == "random":
        return rng.uniform(0.0, BOUNDS, (n, d))
    if layout == "identical":
        return np.full((n, d), 3.0)
    if layout == "clustered":
        return rng.choice([1.0, 1.001, 5.0, 9.0], size=(n, d))
    if layout == "line":
        centers = np.full((n, d), 5.0)
        centers[:, 0] = np.linspace(0.0, BOUNDS, n)
        return centers
    if layout == "powers":  # deep, lopsided tree
        return np.repeat(BOUNDS * 0.5 ** (np.arange(n) % 12)[:, None], d, axis=1)
    if layout == "out_of_bounds":
        return rng.uniform(-3.0, BOUNDS + 3.0, (n, d))
    raise AssertionError(layout)


def _boxes(layout: str, n: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    centers = _centers(layout, n, d)
    half = np.random.default_rng(n).uniform(0.05, 0.6, (n, d))
    return centers - half, centers + half


def _build(lo: np.ndarray, hi: np.ndarray) -> bvh.LBVH:
    d = lo.shape[1]
    tree, order = bvh.build_lbvh(lo, hi, np.zeros(d), np.full(d, BOUNDS))
    np.testing.assert_array_equal(tree.leaf_index[: len(lo)], order)
    return tree


def _assert_pairs_match_brute_force(lo: np.ndarray, hi: np.ndarray) -> None:
    pairs = bvh.enumerate_overlapping_pairs(_build(lo, hi))
    assert pairs.dtype == np.int32
    # Written as "not separated" so that NaN boxes count as overlapping.
    separated = np.any((lo[:, None] > hi[None]) | (hi[:, None] < lo[None]), axis=2)
    expected = np.argwhere(np.triu(~separated, k=1))
    # Comparing sorted rows also rules out duplicates.
    np.testing.assert_array_equal(
        pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))], expected
    )


LAYOUTS = ["random", "identical", "clustered", "line", "powers", "out_of_bounds"]
SIZES = [1, 2, 3, 4, 10, 100, 333]


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_tree_is_valid(layout: str, n: int, d: int) -> None:
    lo, hi = _boxes(layout, n, d)
    tree = _build(lo, hi)

    assert sorted(tree.leaf_index[:n].tolist()) == list(range(n))
    np.testing.assert_array_equal(tree.node_min[:n], lo[tree.leaf_index[:n]])
    np.testing.assert_array_equal(tree.node_max[:n], hi[tree.leaf_index[:n]])
    assert tree.parent[tree.root] == -1

    # Every node except the root is the child of exactly one internal node.
    internal = np.arange(n, 2 * n - 1)
    children = np.concatenate([tree.left[internal], tree.right[internal]])
    assert sorted([*children.tolist(), tree.root]) == list(range(2 * n - 1))
    for node in internal:
        a, b = tree.left[node], tree.right[node]
        assert a < node and b < node
        assert tree.parent[a] == tree.parent[b] == node
        np.testing.assert_array_equal(
            tree.node_min[node], np.minimum(tree.node_min[a], tree.node_min[b])
        )
        np.testing.assert_array_equal(
            tree.node_max[node], np.maximum(tree.node_max[a], tree.node_max[b])
        )


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_pairs_match_brute_force(layout: str, n: int, d: int) -> None:
    _assert_pairs_match_brute_force(*_boxes(layout, n, d))


@pytest.mark.parametrize("d", [2, 3])
def test_nan_box_overlaps_everything(d: int) -> None:
    lo, hi = _boxes("random", 20, d)
    lo[7] = hi[7] = np.nan
    _assert_pairs_match_brute_force(lo, hi)


def test_accepts_float32_boxes() -> None:
    lo, hi = _boxes("random", 50, 2)
    _assert_pairs_match_brute_force(lo.astype(np.float32), hi.astype(np.float32))


def test_rejects_unsupported_dimensions() -> None:
    boxes = np.zeros((4, 4))
    with pytest.raises(ValueError, match="2D and 3D"):
        bvh.build_lbvh(boxes, boxes, np.zeros(4), np.ones(4))


def test_pair_buffer_scales_with_boxes_not_possible_pairs() -> None:
    n = 2000
    lo = np.column_stack([np.arange(n) * 2.0, np.zeros(n)])
    tree, _ = bvh.build_lbvh(lo, lo + 1.0, np.zeros(2), np.array([2.0 * n, 1.0]))
    pairs = bvh.enumerate_overlapping_pairs(tree)
    assert len(pairs) == 0
    # ``base`` owns the whole buffer that the returned pairs are a slice of.
    assert memoryview(pairs.base).nbytes <= 100 * n


def test_pair_buffer_grows_to_hold_every_possible_pair() -> None:
    n = 400
    lo = np.zeros((n, 2))
    tree, _ = bvh.build_lbvh(lo, lo + 1.0, np.zeros(2), np.ones(2))
    pairs = bvh.enumerate_overlapping_pairs(tree)
    expected = np.column_stack(np.triu_indices(n, k=1))
    np.testing.assert_array_equal(pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))], expected)
