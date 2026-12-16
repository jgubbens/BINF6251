import numpy as np
import pandas as pd

TRUNK = "trunk"

# Check that cells, cluster labels, centers and the tree all line up
def _check_inputs(X, labels, centers, tree):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    centers = np.asarray(centers, dtype=float)
    if X.ndim != 2 or centers.ndim != 2 or X.shape[1] != centers.shape[1]:
        raise ValueError("X and centers must be 2D arrays with the same number of columns")
    if labels.shape != (X.shape[0],):
        raise ValueError("labels must have one entry per row of X")
    if len(tree["parent"]) != len(centers):
        raise ValueError("the tree must have one node per cluster center")
    if labels.size and not (0 <= labels.min() and labels.max() < len(centers)):
        raise ValueError(f"labels must be cluster indices in 0..{len(centers) - 1}")
    return X, labels, centers

# Distance along the tree from the root to each cell.
def tree_position(X, labels, centers, tree):
    """
    Each cell is placed on the closest tree edge touching its own cluster
    (the edge to its parent or to one of its children), at the point on that
    edge nearest the cell. Its distance is the distance of the edge's upper
    end plus how far along the edge it sits. This spreads the cells of a
    cluster out along the tree instead of giving them all the same value.

    Parameters:
    X : 2D array
        Cells x features (the same space the clusters were built in).
    labels : array of int
        The cluster each cell belongs to.
    centers : 2D array
        Clusters x features, the center of each cluster.
    tree : dict
        The result of build_tree() for the same clusters.

    Returns
    -------
    position : array of float
        Each cell's distance from the root along the tree, in the same units
        as the tree's edge weights. A tree with one cluster gives 0 for every
        cell.
    """
    X, labels, centers = _check_inputs(X, labels, centers, tree)
    parent, children, distance = tree["parent"], tree["children"], tree["distance"]
    position = np.zeros(len(X))

    for c in range(len(centers)):
        cells = np.flatnonzero(labels == c)
        if len(cells) == 0:
            continue
        # Edges touching cluster c, each written (upper end, lower end)
        edges = [(parent[c], c)] if parent[c] != -1 else []
        edges += [(c, child) for child in children[c]]
        if not edges:  # a tree with one cluster
            position[cells] = distance[c]
            continue

        best_gap = np.full(len(cells), np.inf)
        for a, b in edges:
            along = centers[b] - centers[a]
            length_sq = along @ along
            # How far along the edge the nearest point is, from 0 (at a) to 1 (at b)
            if length_sq > 0:
                t = np.clip((X[cells] - centers[a]) @ along / length_sq, 0.0, 1.0)
            else:
                t = np.zeros(len(cells))
            gap = ((X[cells] - centers[a] - t[:, None] * along) ** 2).sum(axis=1)
            # Keep this edge for the cells it is closest to so far
            closer = gap < best_gap
            best_gap[closer] = gap[closer]
            position[cells[closer]] = distance[a] + t[closer] * (distance[b] - distance[a])
    return position

# Predicted maturity of each cell, from 0 (at the root) to 1 (the farthest cell along the tree)
def predict_maturity(X, labels, centers, tree):
    position = tree_position(X, labels, centers, tree)
    farthest = position.max() if len(position) else 0.0
    return position / farthest if farthest > 0 else np.zeros_like(position)

# Number of cells in each kept cluster's subtree
# Cells in pruned clusters are counted at the kept cluster their spur attaches to
def subtree_cells(labels, tree):
    k = len(tree["parent"])
    attach = np.asarray(tree["attach"])
    cells = np.bincount(attach[np.asarray(labels, dtype=int)], minlength=k).astype(int)
    # Go through the nodes leaves-first and add each kept node's total to its parent
    for v in reversed(tree["order"]):
        u = tree["parent"][v]
        if u != -1 and tree["kept"][v]:
            cells[u] += cells[v]
    return cells

# Predict the branch of each cluster
def assign_branches(labels, tree, min_branch_size=0.1):
    """
    Walking down from the root, a split is real if at least two of its kept
    children each lead to at least min_branch_size of all cells. Each of
    those children starts a new branch, named branch_1, branch_2, ... in the
    order they are reached. Smaller children stay on their parent's branch,
    which folds short leftover spurs back into the trunk or branch they came
    from. Clusters before the first real split are on the trunk, and pruned
    clusters take the branch of the cluster their spur attaches to.

    Parameters:
    labels : array of int
        The cluster each cell belongs to.
    tree : dict
        The result of build_tree() for the same clusters.
    min_branch_size : float
        Fraction of all cells (0 to 1) a child must lead to for a split to
        count. 0 makes every split real.

    Returns
    -------
    cluster_branch : list of str
        The branch of every cluster: "trunk" or "branch_<n>".
    splits : list of int
        The clusters where real splits happen, in the order they are reached.
    """
    if not 0 <= min_branch_size <= 1:
        raise ValueError(f"min_branch_size must be between 0 and 1, got {min_branch_size}")
    parent, kept, attach = tree["parent"], tree["kept"], tree["attach"]
    cells = subtree_cells(labels, tree)
    total = len(labels)
    branch = [None] * len(parent)
    splits = []
    n_branches = 0

    for u in tree["order"]:
        if not kept[u]:
            continue
        if parent[u] == -1:
            branch[u] = TRUNK
        kids = [c for c in tree["children"][u] if kept[c]]
        large = [c for c in kids if cells[c] >= min_branch_size * total]
        is_split = len(large) >= 2
        if is_split:
            splits.append(u)
        for c in kids:
            if is_split and c in large:
                n_branches += 1
                branch[c] = f"branch_{n_branches}"
            else:
                branch[c] = branch[u]

    cluster_branch = [branch[attach[c]] for c in range(len(parent))]
    return cluster_branch, splits

# Predict every cell's maturity and branch
# tree is the result of build_tree() for the same clusters
def predict(X, labels, centers, tree, min_branch_size=0.1):
    labels = np.asarray(labels)
    maturity = predict_maturity(X, labels, centers, tree)
    cluster_branch, splits = assign_branches(labels, tree, min_branch_size)
    return {
        "maturity": maturity,
        "branch": np.array([cluster_branch[c] for c in labels], dtype=object),
        "cluster_branch": cluster_branch,
        "splits": splits,
    }

# Build prediction table with one row per cell - cluster, predicted maturity, and predicted branch
def prediction_table(cell_ids, labels, prediction):
    return pd.DataFrame(
        {
            "cluster": labels,
            "predicted_maturity": prediction["maturity"],
            "predicted_branch": prediction["branch"],
        },
        index=pd.Index(cell_ids, name="cell"),
    )
