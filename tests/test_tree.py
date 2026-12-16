"""Tests for rooting, pruning and tracing lineages (src/tree.py).
Generated entirely by Claude Opus 5.5 with detailed instructions of expected functionality.

The tests use three kinds of trees:
    - the 7-node validation example from CONCEPT.md, which has two real branches
    - a small hand-built tree with known spurs, so pruning can be checked exactly
    - random trees, to check properties that should hold for any input
The last test runs the whole pipeline on a generated prototype dataset.
"""

import math

import numpy as np
import pandas as pd
import pytest

from scripts.get_data import generate_prototype
from scripts.preprocess import preprocess
from src.algorithm import kruskal
from src.graph import build_edges
from src.main import run
from src.tree import (
    adjacency,
    attach_points,
    branch_points,
    build_tree,
    children_of,
    deepest_distance,
    lineage_paths,
    long_edges,
    prune_spurs,
    root_tree,
)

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

# Hand-built tree, rooted at 0. Every edge has weight 1 unless marked.
#
#                         3 --- 4
#                       /
#   0 --- 1 --- 2 ----<
#         |             \
#        5 (0.5)          6 --- 7
#         |
#        8 (0.1)
#
# Longest root-to-leaf distance is 4 (to 4 and to 7), so with the default
# fraction of 0.2 a side branch shorter than 0.8 is pruned:
#   - 5-8 leaves 1 with length 0.6: pruned, along with 8
#   - 6-7 leaves 2 with length 2.0: kept (a real branch)
HAND_EDGES = [
    (1.0, 0, 1),
    (1.0, 1, 2),
    (1.0, 2, 3),
    (1.0, 3, 4),
    (0.5, 1, 5),
    (0.1, 5, 8),
    (1.0, 2, 6),
    (1.0, 6, 7),
]
HAND_K = 9


def seven_node_tree(root=0, **kwargs):
    mst_edges, _ = kruskal(len(SEVEN_NODES), build_edges(SEVEN_NODES))
    return build_tree(len(SEVEN_NODES), mst_edges, root, **kwargs)


def random_tree(seed):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(rng.integers(2, 40), 5))
    mst_edges, _ = kruskal(len(points), build_edges(points))
    root = int(rng.integers(len(points)))
    return len(points), mst_edges, root


def ancestors(parent, v):
    """Every node above v, from its parent up to the root."""
    out = []
    while parent[v] != -1:
        v = parent[v]
        out.append(v)
    return out


# --- CONCEPT.md 7-node example -------------------------------------------

def test_seven_node_tree_is_rooted_at_node_0():
    tree = seven_node_tree()
    assert tree["parent"] == [-1, 0, 1, 2, 3, 2, 5]
    assert tree["depth"] == [0, 1, 2, 3, 4, 3, 4]
    assert tree["distance"] == pytest.approx(
        [0, 5, 10, 10 + DIAG, 10 + 2 * DIAG, 10 + DIAG, 10 + 2 * DIAG]
    )


def test_seven_node_tree_has_two_lineages_splitting_at_node_2():
    tree = seven_node_tree()
    assert tree["paths"] == [[0, 1, 2, 3, 4], [0, 1, 2, 5, 6]]
    assert tree["branch_points"] == [2]
    assert all(tree["kept"])  # both branches are real, nothing is pruned
    assert tree["long_edges"] == []


def test_seven_node_tree_rooted_in_the_middle():
    # Rooting at node 2 turns the trunk 0-1 into a third lineage.
    tree = seven_node_tree(root=2)
    assert tree["parent"][2] == -1
    assert tree["parent"][0] == 1 and tree["parent"][1] == 2
    assert tree["paths"] == [[2, 1, 0], [2, 3, 4], [2, 5, 6]]
    assert tree["branch_points"] == [2]


# --- root_tree ------------------------------------------------------------

def test_order_lists_every_parent_before_its_children():
    parent, _, _, order = root_tree(HAND_K, HAND_EDGES, 0)
    position = {v: i for i, v in enumerate(order)}
    assert sorted(order) == list(range(HAND_K))
    for v, u in enumerate(parent):
        if u != -1:
            assert position[u] < position[v]


def test_distance_is_summed_edge_weight_from_root():
    _, depth, distance, _ = root_tree(HAND_K, HAND_EDGES, 0)
    assert depth[8] == 3
    assert distance[8] == pytest.approx(1.6)  # 1 + 0.5 + 0.1
    assert distance[7] == pytest.approx(4.0)


def test_single_node_tree():
    tree = build_tree(1, [], 0)
    assert tree["parent"] == [-1]
    assert tree["paths"] == [[0]]
    assert tree["branch_points"] == []
    assert tree["kept"] == [True]


def test_disconnected_tree_is_rejected():
    # Node 3 has no edge to the rest of the tree.
    with pytest.raises(ValueError, match="not connected"):
        root_tree(4, [(1.0, 0, 1), (1.0, 1, 2)], 0)


@pytest.mark.parametrize("root", [-1, 3])
def test_root_outside_tree_is_rejected(root):
    with pytest.raises(ValueError, match="outside"):
        root_tree(3, [(1.0, 0, 1), (1.0, 1, 2)], root)


def test_edge_outside_tree_is_rejected():
    with pytest.raises(ValueError, match="outside"):
        adjacency(3, [(1.0, 0, 5)])


# --- lineage_paths and branch_points (no pruning) --------------------------

def test_unpruned_paths_end_at_every_leaf():
    parent, _, _, _ = root_tree(HAND_K, HAND_EDGES, 0)
    assert lineage_paths(parent, 0) == [[0, 1, 2, 3, 4], [0, 1, 2, 6, 7], [0, 1, 5, 8]]
    assert branch_points(parent) == [1, 2]


def test_children_of_inverts_parent():
    parent = [-1, 0, 1, 1, 0]
    assert children_of(parent) == [[1, 4], [2, 3], [], [], []]


def test_deepest_distance():
    parent, _, distance, order = root_tree(HAND_K, HAND_EDGES, 0)
    deepest = deepest_distance(parent, order, distance)
    assert deepest[0] == pytest.approx(4.0)
    assert deepest[5] == pytest.approx(1.6)  # the farthest node below 5 is 8
    assert deepest[6] == pytest.approx(4.0)


# --- prune_spurs ------------------------------------------------------------

def test_short_spur_is_pruned_with_everything_below_it():
    tree = build_tree(HAND_K, HAND_EDGES, 0)
    pruned = [v for v in range(HAND_K) if not tree["kept"][v]]
    assert pruned == [5, 8]
    assert tree["paths"] == [[0, 1, 2, 3, 4], [0, 1, 2, 6, 7]]
    assert tree["branch_points"] == [2]


def test_pruned_nodes_attach_where_their_spur_joins():
    tree = build_tree(HAND_K, HAND_EDGES, 0)
    assert tree["attach"][5] == 1
    assert tree["attach"][8] == 1
    # Kept nodes attach to themselves
    assert all(tree["attach"][v] == v for v in range(HAND_K) if tree["kept"][v])


def test_pruning_keeps_the_full_tree_fields():
    # parent, depth and distance still describe every node, pruned or not.
    tree = build_tree(HAND_K, HAND_EDGES, 0)
    assert tree["parent"][8] == 5
    assert tree["children"][1] == [2, 5]


def test_fraction_zero_turns_pruning_off():
    tree = build_tree(HAND_K, HAND_EDGES, 0, min_branch_fraction=0)
    assert all(tree["kept"])
    assert len(tree["paths"]) == 3


def test_fraction_one_keeps_only_the_longest_child_at_each_split():
    tree = build_tree(HAND_K, HAND_EDGES, 0, min_branch_fraction=1)
    # 3 and 6 tie on length (both reach distance 4), so the lower index wins.
    assert tree["paths"] == [[0, 1, 2, 3, 4]]
    assert tree["branch_points"] == []


def test_longest_child_is_kept_even_when_every_child_is_short():
    # A long trunk 0-1 then two short children of 1: both are under the
    # cutoff, but the longer one (3) is kept so the tree still has an end.
    edges = [(10.0, 0, 1), (0.1, 1, 2), (0.2, 1, 3)]
    tree = build_tree(4, edges, 0)
    assert tree["kept"] == [True, True, False, True]
    assert tree["paths"] == [[0, 1, 3]]


def test_ties_between_children_go_to_the_lower_index():
    edges = [(10.0, 0, 1), (0.1, 1, 3), (0.1, 1, 2)]
    tree = build_tree(4, edges, 0)
    assert tree["kept"] == [True, True, True, False]


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_invalid_fraction_is_rejected(fraction):
    parent, _, distance, order = root_tree(HAND_K, HAND_EDGES, 0)
    with pytest.raises(ValueError, match="min_branch_fraction"):
        prune_spurs(parent, order, distance, fraction)


def test_attach_points_walks_up_to_a_kept_node():
    parent = [-1, 0, 1, 2]
    assert attach_points(parent, [True, True, False, False]) == [0, 1, 1, 1]


# --- properties on random trees ---------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_pruned_tree_is_a_connected_subtree(seed):
    k, mst_edges, root = random_tree(seed)
    tree = build_tree(k, mst_edges, root)
    kept, parent = tree["kept"], tree["parent"]

    assert kept[root]
    # Every kept node's parent is kept, so the kept nodes form one piece
    for v in range(k):
        if kept[v] and v != root:
            assert kept[parent[v]]
    # Every pruned node attaches to a kept node above it
    for v in range(k):
        if not kept[v]:
            assert kept[tree["attach"][v]]
            assert tree["attach"][v] in ancestors(parent, v)


@pytest.mark.parametrize("seed", range(20))
def test_paths_cover_the_kept_nodes(seed):
    k, mst_edges, root = random_tree(seed)
    tree = build_tree(k, mst_edges, root)

    on_a_path = set()
    for path in tree["paths"]:
        assert path[0] == root
        # Consecutive nodes on a path are parent and child
        for u, v in zip(path, path[1:]):
            assert tree["parent"][v] == u
        on_a_path.update(path)
    assert on_a_path == {v for v in range(k) if tree["kept"][v]}


@pytest.mark.parametrize("seed", range(20))
def test_pruning_never_removes_the_farthest_leaf(seed):
    k, mst_edges, root = random_tree(seed)
    tree = build_tree(k, mst_edges, root)
    unpruned = build_tree(k, mst_edges, root, min_branch_fraction=0)

    farthest = max(range(k), key=lambda v: tree["distance"][v])
    assert tree["kept"][farthest]
    assert 1 <= len(tree["paths"]) <= len(unpruned["paths"])


# --- long_edges -------------------------------------------------------------

def test_outlier_edge_is_flagged():
    edges = [(1.0, 0, 1), (1.1, 1, 2), (0.9, 2, 3), (1.0, 3, 4), (10.0, 4, 5)]
    flagged, cutoff = long_edges(edges)
    assert flagged == [(10.0, 4, 5)]
    assert 1.1 < cutoff < 10.0


def test_equal_edges_are_not_flagged():
    flagged, cutoff = long_edges([(2.0, 0, 1), (2.0, 1, 2), (2.0, 2, 3)])
    assert flagged == []
    assert cutoff == pytest.approx(2.0)


def test_flagged_edges_are_heaviest_first():
    edges = [(1.0, 0, 1)] * 8 + [(20.0, 1, 2), (30.0, 2, 3)]
    flagged, _ = long_edges(edges)
    assert flagged == [(30.0, 2, 3), (20.0, 1, 2)]


def test_no_edges():
    assert long_edges([]) == ([], float("inf"))


def test_negative_iqr_factor_is_rejected():
    with pytest.raises(ValueError, match="iqr_factor"):
        long_edges([(1.0, 0, 1)], iqr_factor=-1)


# --- end to end on prototype data -------------------------------------------

def test_prototype_tree_finds_both_branches():
    # Generate, preprocess, cluster, build the MST and root it, all with the
    # default settings. At least one kept lineage should end in a cluster
    # that is mostly branch A, and another in one that is mostly branch B.
    counts, maturity, branch, _, metadata = generate_prototype(seed=0)
    X, _ = preprocess(counts)
    result = run(X, cells_per_cluster=20, seed=0, root_cell=metadata["root_cell"])
    assert result["n_components"] == 1

    tree = build_tree(len(result["centers"]), result["mst_edges"], result["root_cluster"])
    ends = set()
    for path in tree["paths"]:
        in_leaf = result["labels"] == path[-1]
        ends.add(pd.Series(branch[in_leaf]).mode()[0])
    assert {"A", "B"} <= ends

    # Clusters farther along the tree should be more mature on average
    k = len(result["centers"])
    cluster_maturity = [maturity[result["labels"] == c].mean() for c in range(k)]
    assert np.corrcoef(tree["distance"], cluster_maturity)[0, 1] > 0.7
