"""Tests for Kruskal's algorithm (src/algorithm.py).
Generated entirely by Claude Opus 5.5 with detailed instructions of expected functionality.

The main test is the 7-node validation example from CONCEPT.md: seven
cluster centers in 2D, run through build_edges and kruskal, which should
accept and reject edges exactly as the table in CONCEPT.md describes.
"""

import math

import numpy as np
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from src.algorithm import find, kruskal, union
from src.graph import build_edges

# Cluster centers from the CONCEPT.md validation example (PC1, PC2).
SEVEN_NODES = np.array([
    (0, 0),
    (5, 0),
    (10, 0),
    (12, 2),
    (14, 4),
    (12, -2),
    (14, -4),
])

DIAG = math.sqrt(8)  # 2.828, the distance between diagonal neighbours

# The first seven edges in processing order, from the CONCEPT.md table.
EXPECTED_ORDER = [
    ((2, 3), DIAG, "accept"),
    ((2, 5), DIAG, "accept"),
    ((3, 4), DIAG, "accept"),
    ((5, 6), DIAG, "accept"),
    ((3, 5), 4.0, "reject"),  # would form the loop 2-3-5
    ((0, 1), 5.0, "accept"),
    ((1, 2), 5.0, "accept"),
]


# --- CONCEPT.md 7-node example -------------------------------------------

def test_seven_node_edges_processed_in_expected_order():
    edges = sorted(build_edges(SEVEN_NODES))
    assert len(edges) == 21  # every pair of 7 nodes

    for (w, u, v), (pair, expected_w, _) in zip(edges, EXPECTED_ORDER):
        assert (u, v) == pair
        assert w == pytest.approx(expected_w)


def test_seven_node_tree_matches_concept_example():
    mst_edges, n_components = kruskal(len(SEVEN_NODES), build_edges(SEVEN_NODES))

    accepted = [pair for pair, _, result in EXPECTED_ORDER if result == "accept"]
    assert [(u, v) for _, u, v in mst_edges] == accepted
    assert (3, 5) not in [(u, v) for _, u, v in mst_edges]
    assert n_components == 1
    assert sum(w for w, _, _ in mst_edges) == pytest.approx(4 * DIAG + 10)


# --- kruskal --------------------------------------------------------------

def test_spanning_tree_has_k_minus_1_edges_and_no_loops():
    mst_edges, n_components = kruskal(len(SEVEN_NODES), build_edges(SEVEN_NODES))
    assert len(mst_edges) == len(SEVEN_NODES) - 1

    # Re-adding the tree edges to a fresh union-find never joins two
    # nodes that are already connected, so the tree has no loops.
    parent = list(range(len(SEVEN_NODES)))
    size = [1] * len(SEVEN_NODES)
    for _, u, v in mst_edges:
        a, b = find(parent, u), find(parent, v)
        assert a != b
        union(parent, size, a, b)


def test_disconnected_graph_returns_forest():
    # Nodes {0, 1} and {2, 3} have no edge between them.
    mst_edges, n_components = kruskal(4, [(1.0, 0, 1), (2.0, 2, 3)])
    assert mst_edges == [(1.0, 0, 1), (2.0, 2, 3)]
    assert n_components == 2


@pytest.mark.parametrize("k", [0, 1])
def test_trivial_graphs(k):
    assert kruskal(k, []) == ([], k)


def test_ties_are_broken_by_node_index():
    # Equal weights: the result must not depend on the input order.
    edges = [(1.0, 1, 2), (1.0, 0, 2), (1.0, 0, 1)]
    assert kruskal(3, edges) == kruskal(3, list(reversed(edges)))
    assert kruskal(3, edges)[0] == [(1.0, 0, 1), (1.0, 0, 2)]


@pytest.mark.parametrize("seed", range(20))
def test_total_weight_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(rng.integers(2, 40), 5))

    mst_edges, n_components = kruskal(len(points), build_edges(points))
    expected = minimum_spanning_tree(squareform(pdist(points))).sum()

    assert n_components == 1
    assert len(mst_edges) == len(points) - 1
    assert sum(w for w, _, _ in mst_edges) == pytest.approx(expected)


@pytest.mark.parametrize("edges, message", [
    ([(1.0, 0, 5)], "outside"),
    ([(1.0, -1, 2)], "outside"),
    ([(float("nan"), 0, 1)], "non-finite"),
    ([(float("inf"), 0, 1)], "non-finite"),
])
def test_invalid_edges_are_rejected(edges, message):
    with pytest.raises(ValueError, match=message):
        kruskal(3, edges)


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        kruskal(-1, [])


# --- union-find -----------------------------------------------------------

def test_find_compresses_paths():
    parent = [0, 0, 1, 2]  # chain 3 -> 2 -> 1 -> 0
    assert find(parent, 3) == 0
    assert parent[3] in (0, 1)  # path halving moved 3 closer to the root


def test_union_attaches_smaller_set_to_larger():
    parent = [0, 0, 2]
    size = [2, 1, 1]
    root = union(parent, size, 2, 0)  # set {2} into set {0, 1}
    assert root == 0
    assert parent[2] == 0
    assert size[0] == 3
