"""Tests for predicting cell maturity and branch (src/predictions.py).
Generated entirely by Claude Opus 5.5 with detailed instructions of expected functionality.

Most tests use the 7-node validation example from CONCEPT.md, with cells
placed at hand-picked points so their positions along the tree are known
exactly. Branch tests use small hand-built trees with chosen cell counts.
The last test runs the whole pipeline on a generated prototype dataset.
"""

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from scripts.get_data import generate_prototype
from scripts.preprocess import preprocess
from src.algorithm import kruskal
from src.graph import build_edges, build_graph
from src.main import run
from src.predictions import (
    TRUNK,
    assign_branches,
    predict,
    predict_maturity,
    prediction_table,
    subtree_cells,
    tree_position,
)
from src.tree import build_tree

# Cluster centers from the CONCEPT.md validation example (PC1, PC2).
SEVEN_NODES = np.array([
    (0, 0),
    (5, 0),
    (10, 0),
    (12, 2),
    (14, 4),
    (12, -2),
    (14, -4),
], dtype=float)
DIAG = math.sqrt(8)  # 2.828, the distance between diagonal neighbours


def seven_node_tree(root=0):
    mst_edges, _ = kruskal(len(SEVEN_NODES), build_edges(SEVEN_NODES))
    return build_tree(len(SEVEN_NODES), mst_edges, root)


def cells_per_cluster(counts):
    """Cluster labels with counts[c] cells in cluster c."""
    return np.repeat(np.arange(len(counts)), counts)


# --- tree_position ----------------------------------------------------------

@pytest.mark.parametrize("point, cluster, expected", [
    ((0, 0), 0, 0.0),                    # at the root
    ((2.5, 0), 1, 2.5),                  # halfway along edge 0-1
    ((7, 0), 1, 7.0),                    # on edge 1-2, the edge to cluster 1's child
    ((11, 1), 3, 10 + DIAG / 2),         # halfway along edge 2-3
    ((13, -3), 6, 10 + 1.5 * DIAG),      # halfway along edge 5-6
])
def test_cells_on_an_edge_get_their_distance_along_it(point, cluster, expected):
    tree = seven_node_tree()
    position = tree_position([point], [cluster], SEVEN_NODES, tree)
    assert position[0] == pytest.approx(expected)


def test_distance_off_the_tree_is_ignored():
    # (5, 3) sits 3 units above cluster 1's center. Only its position along
    # the tree counts, not how far it is from the tree.
    tree = seven_node_tree()
    assert tree_position([(5, 3)], [1], SEVEN_NODES, tree)[0] == pytest.approx(5.0)


def test_cells_past_the_ends_of_the_tree_are_clipped():
    tree = seven_node_tree()
    # Before the root, and past the end of leaf 4
    position = tree_position([(-3, 0), (16, 6)], [0, 4], SEVEN_NODES, tree)
    assert position == pytest.approx([0.0, 10 + 2 * DIAG])


def test_cells_at_cluster_centers_get_the_cluster_distance():
    tree = seven_node_tree()
    labels = np.arange(len(SEVEN_NODES))
    position = tree_position(SEVEN_NODES, labels, SEVEN_NODES, tree)
    assert position == pytest.approx(tree["distance"])


@pytest.mark.parametrize("seed", range(10))
def test_cells_at_cluster_centers_on_random_trees(seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(rng.integers(2, 30), 4))
    mst_edges, _ = kruskal(len(centers), build_edges(centers))
    tree = build_tree(len(centers), mst_edges, int(rng.integers(len(centers))))
    position = tree_position(centers, np.arange(len(centers)), centers, tree)
    assert position == pytest.approx(tree["distance"])


def test_single_cluster_gives_zero():
    tree = build_tree(1, [], 0)
    position = tree_position([(1, 2), (3, 4)], [0, 0], [(2, 3)], tree)
    assert list(position) == [0.0, 0.0]


def test_clusters_with_identical_centers():
    # Two clusters at the same point: the edge between them has length 0.
    centers = np.array([(0, 0), (0, 0), (4, 0)], dtype=float)
    tree = build_tree(3, [(0.0, 0, 1), (4.0, 1, 2)], 0)
    position = tree_position([(0, 1), (2, 0)], [1, 1], centers, tree)
    assert position == pytest.approx([0.0, 2.0])


# --- predict_maturity -------------------------------------------------------

def test_maturity_runs_from_0_to_1():
    tree = seven_node_tree()
    labels = np.arange(len(SEVEN_NODES))
    maturity = predict_maturity(SEVEN_NODES, labels, SEVEN_NODES, tree)
    assert maturity[0] == 0.0
    assert maturity.max() == pytest.approx(1.0)
    # The two leaves are the same distance from the root, so both are 1
    assert maturity[4] == pytest.approx(1.0) and maturity[6] == pytest.approx(1.0)


def test_maturity_is_zero_when_every_cell_is_at_the_root():
    tree = build_tree(1, [], 0)
    assert list(predict_maturity([(1, 1), (2, 2)], [0, 0], [(1.5, 1.5)], tree)) == [0.0, 0.0]


@pytest.mark.parametrize("seed", range(5))
def test_maturity_follows_a_straight_line_of_cells(seed):
    # Cells spread along a line, rooted at the leftmost: predicted maturity
    # should be in almost exactly the same order as position on the line.
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 100, size=200))
    X = np.column_stack([x, rng.normal(scale=0.5, size=200)])
    labels, centers, edges = build_graph(X, cells_per_cluster=10, seed=seed)
    mst_edges, _ = kruskal(len(centers), edges)
    tree = build_tree(len(centers), mst_edges, int(labels[0]))

    maturity = predict_maturity(X, labels, centers, tree)
    assert spearmanr(maturity, x).statistic > 0.99


# --- subtree_cells ----------------------------------------------------------

def test_subtree_cells_counts_every_cell_below_a_cluster():
    tree = seven_node_tree()
    labels = cells_per_cluster([1, 2, 3, 4, 5, 6, 7])
    cells = subtree_cells(labels, tree)
    assert cells[0] == 28          # the root's subtree is every cell
    assert cells[2] == 3 + 4 + 5 + 6 + 7
    assert cells[3] == 4 + 5       # clusters 3 and 4
    assert cells[6] == 7


def test_cells_in_pruned_clusters_count_at_their_attach_point():
    # Spur 1-5 (length 0.5) is pruned: longest distance is 3, cutoff 0.6.
    edges = [(1.0, 0, 1), (1.0, 1, 2), (1.0, 2, 3), (0.5, 1, 4)]
    tree = build_tree(5, edges, 0)
    assert tree["kept"] == [True, True, True, True, False]
    labels = cells_per_cluster([1, 1, 1, 1, 10])
    cells = subtree_cells(labels, tree)
    assert cells[1] == 13          # its own cell, the 10 pruned cells, and 2 and 3
    assert cells[4] == 0


# --- assign_branches --------------------------------------------------------

def test_seven_node_tree_splits_into_two_branches():
    tree = seven_node_tree()
    labels = cells_per_cluster([10] * 7)
    cluster_branch, splits = assign_branches(labels, tree)
    assert splits == [2]
    assert cluster_branch == [TRUNK, TRUNK, TRUNK,
                              "branch_1", "branch_1", "branch_2", "branch_2"]


def test_small_side_is_folded_into_the_trunk():
    # Only 2 of 52 cells are past cluster 5, under the 10% cutoff.
    tree = seven_node_tree()
    labels = cells_per_cluster([10, 10, 10, 10, 10, 1, 1])
    cluster_branch, splits = assign_branches(labels, tree)
    assert splits == []
    assert set(cluster_branch) == {TRUNK}


def test_min_branch_size_zero_makes_every_split_real():
    tree = seven_node_tree()
    labels = cells_per_cluster([10, 10, 10, 10, 10, 1, 1])
    _, splits = assign_branches(labels, tree, min_branch_size=0)
    assert splits == [2]


def test_min_branch_size_one_allows_no_split():
    tree = seven_node_tree()
    labels = cells_per_cluster([10] * 7)
    cluster_branch, splits = assign_branches(labels, tree, min_branch_size=1)
    assert splits == []
    assert set(cluster_branch) == {TRUNK}


def test_nested_splits_get_new_branch_names():
    # 0 - 1 splits into 2 and 3, then 2 splits into 4 and 5.
    edges = [(1.0, 0, 1), (1.0, 1, 2), (1.0, 1, 3), (1.0, 2, 4), (1.0, 2, 5)]
    tree = build_tree(6, edges, 0)
    labels = cells_per_cluster([10] * 6)
    cluster_branch, splits = assign_branches(labels, tree)
    assert splits == [1, 2]
    assert cluster_branch == [TRUNK, TRUNK, "branch_1", "branch_2", "branch_3", "branch_4"]


def test_root_in_the_middle_splits_three_ways():
    tree = seven_node_tree(root=2)
    labels = cells_per_cluster([10] * 7)
    cluster_branch, splits = assign_branches(labels, tree)
    assert splits == [2]
    assert cluster_branch[2] == TRUNK
    assert cluster_branch[0] == cluster_branch[1] == "branch_1"
    assert cluster_branch[3] == cluster_branch[4] == "branch_2"
    assert cluster_branch[5] == cluster_branch[6] == "branch_3"


def test_pruned_clusters_take_their_attach_point_branch():
    # 0 - 1 splits into 2-3 and 4-5. Spur 4-6 (length 0.1) is pruned and attaches to 4.
    edges = [(1.0, 0, 1), (1.0, 1, 2), (1.0, 2, 3), (1.0, 1, 4), (1.0, 4, 5), (0.1, 4, 6)]
    tree = build_tree(7, edges, 0)
    assert not tree["kept"][6] and tree["attach"][6] == 4
    labels = cells_per_cluster([10] * 7)
    cluster_branch, _ = assign_branches(labels, tree)
    assert cluster_branch[6] == cluster_branch[4] == "branch_2"


@pytest.mark.parametrize("size", [-0.1, 1.5])
def test_invalid_min_branch_size_is_rejected(size):
    with pytest.raises(ValueError, match="min_branch_size"):
        assign_branches(cells_per_cluster([1] * 7), seven_node_tree(), size)


# --- predict and prediction_table -------------------------------------------

def test_predict_gives_one_maturity_and_branch_per_cell():
    tree = seven_node_tree()
    labels = cells_per_cluster([10] * 7)
    X = SEVEN_NODES[labels]
    prediction = predict(X, labels, SEVEN_NODES, tree)

    assert prediction["maturity"].shape == (70,)
    assert len(prediction["branch"]) == 70
    assert prediction["splits"] == [2]
    for cell, c in enumerate(labels):
        assert prediction["branch"][cell] == prediction["cluster_branch"][c]


def test_prediction_table_has_one_row_per_cell():
    tree = seven_node_tree()
    labels = np.array([0, 3, 6])
    prediction = predict(SEVEN_NODES[labels], labels, SEVEN_NODES, tree)
    table = prediction_table(["a", "b", "c"], labels, prediction)

    assert list(table.index) == ["a", "b", "c"]
    assert table.index.name == "cell"
    assert list(table.columns) == ["cluster", "predicted_maturity", "predicted_branch"]
    assert list(table["cluster"]) == [0, 3, 6]
    assert table.loc["a", "predicted_maturity"] == 0.0
    assert table.loc["c", "predicted_maturity"] == pytest.approx(1.0)


# --- input checks -----------------------------------------------------------

@pytest.mark.parametrize("X, labels, centers, message", [
    ([(0, 0, 0)], [0], SEVEN_NODES, "same number of columns"),
    ([(0, 0), (1, 1)], [0], SEVEN_NODES, "one entry per row"),
    ([(0, 0)], [7], SEVEN_NODES, "cluster indices"),
    ([(0, 0)], [-1], SEVEN_NODES, "cluster indices"),
    ([(0, 0)], [0], SEVEN_NODES[:3], "one node per cluster"),
])
def test_mismatched_inputs_are_rejected(X, labels, centers, message):
    with pytest.raises(ValueError, match=message):
        tree_position(X, labels, centers, seven_node_tree())


# --- end to end on prototype data -------------------------------------------

def test_prototype_predictions():
    # Generate, preprocess, cluster, build the tree and predict, all with the
    # default settings. The two predicted branches should each be mostly one
    # of the true branches A and B, and predicted maturity should follow the
    # true maturity.
    counts, maturity, branch, _, metadata = generate_prototype(seed=0)
    X, _ = preprocess(counts)
    result = run(X, cells_per_cluster=20, seed=0, root_cell=metadata["root_cell"])
    tree = build_tree(len(result["centers"]), result["mst_edges"], result["root_cluster"])
    prediction = predict(X, result["labels"], result["centers"], tree)

    assert prediction["maturity"][metadata["root_cell"]] < 0.2
    assert spearmanr(prediction["maturity"], maturity).statistic > 0.7

    predicted = prediction["branch"]
    names = sorted(set(predicted) - {TRUNK})
    assert len(names) == 2
    majority = []
    correct = 0
    for name in names:
        values, counts_ = np.unique(branch[predicted == name], return_counts=True)
        majority.append(values[counts_.argmax()])
        correct += counts_.max()
    assert sorted(majority) == ["A", "B"]
    assert correct / np.isin(predicted, names).sum() > 0.85
