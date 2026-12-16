import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import numpy as np
import pandas as pd

from src.algorithm import kruskal
from src.graph import build_graph
from src.predictions import TRUNK, predict, prediction_table
from src.tree import build_tree

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"

# Figure colors: trunk in gray, branches in a fixed order (first three are colorblind-safe together)
TRUNK_COLOR = "#8a8a8a"
BRANCH_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_COLOR = "#1a1a1a"


def run(X, cells_per_cluster, seed, root_cell,
        min_branch_fraction=0.2, min_branch_size=0.1, iqr_factor=1.5):
    if not 0 <= root_cell < len(X):
        raise ValueError(f"root cell {root_cell} is outside 0..{len(X) - 1}")
    labels, centers, edges = build_graph(X, cells_per_cluster, seed)
    mst_edges, n_components = kruskal(len(centers), edges)
    root_cluster = int(labels[root_cell])
    tree = build_tree(len(centers), mst_edges, root_cluster, iqr_factor, min_branch_fraction)
    prediction = predict(X, labels, centers, tree, min_branch_size)
    return {
        "labels": labels,
        "centers": centers,
        "mst_edges": mst_edges,
        "n_components": n_components,
        "root_cluster": root_cluster,
        "tree": tree,
        "prediction": prediction,
    }


def save_results(result, cell_ids, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    tree, prediction = result["tree"], result["prediction"]

    pd.DataFrame({"cluster": result["labels"]}, index=cell_ids).to_csv(out_dir / "clusters.csv")

    # Tree edges, with low-confidence (unusually long) edges marked
    long = {(u, v) for _, u, v in tree["long_edges"]}
    mst = pd.DataFrame(result["mst_edges"], columns=["weight", "u", "v"])[["u", "v", "weight"]]
    mst["low_confidence"] = [(u, v) in long for u, v in zip(mst["u"], mst["v"])]
    mst.to_csv(out_dir / "mst.csv", index=False, float_format="%.6f")

    # One row per lineage: the clusters from the root to its end, and the branch it ends on
    lineages = pd.DataFrame({
        "lineage": range(1, len(tree["paths"]) + 1),
        "branch": [prediction["cluster_branch"][p[-1]] for p in tree["paths"]],
        "length": [tree["distance"][p[-1]] for p in tree["paths"]],
        "clusters": ["-".join(map(str, p)) for p in tree["paths"]],
    })
    lineages.to_csv(out_dir / "lineages.csv", index=False, float_format="%.6f")

    table = prediction_table(cell_ids, result["labels"], prediction)
    table.to_csv(out_dir / "predictions.csv", float_format="%.6f")


def label_check(result, true_labels):
    labels = result["labels"]
    k = len(result["centers"])
    maturity = true_labels["true_maturity"].to_numpy()
    branch = true_labels["true_branch"].to_numpy()

    cluster_maturity = []
    majority = []
    purity = []
    for c in range(k):
        in_cluster = labels == c
        cluster_maturity.append(maturity[in_cluster].mean())
        shares = pd.Series(branch[in_cluster]).value_counts(normalize=True)
        majority.append(shares.index[0])
        purity.append(shares.iloc[0])
    cluster_maturity = np.array(cluster_maturity)

    edge_gap = []
    ab_edges = 0
    for _, u, v in result["mst_edges"]:
        edge_gap.append(abs(cluster_maturity[u] - cluster_maturity[v]))
        if {majority[u], majority[v]} == {"A", "B"}:
            ab_edges += 1

    iu = np.triu_indices(k, 1)
    random_gap = np.abs(cluster_maturity[:, None] - cluster_maturity[None, :])[iu]

    # Predicted against true maturity, compared by rank
    predicted = result["prediction"]
    maturity_rank = pd.Series(predicted["maturity"]).corr(pd.Series(maturity), method="spearman")

    # Cells truly past the split that land on a predicted branch whose cells are mostly their true branch.
    # Cells predicted as trunk count as wrong.
    on_branch = branch != TRUNK
    matched = 0
    for name in set(predicted["branch"]) - {TRUNK}:
        values = pd.Series(branch[predicted["branch"] == name]).value_counts()
        values = values.drop(TRUNK, errors="ignore")
        if len(values):
            matched += values.iloc[0]
    branch_match = matched / on_branch.sum() if on_branch.any() else 0.0

    return {
        "cluster_maturity": cluster_maturity,
        "branch_purity": float(np.mean(purity)),
        "edge_gap": float(np.mean(edge_gap)) if edge_gap else 0.0,
        "random_gap": float(random_gap.mean()) if len(random_gap) else 0.0,
        "ab_edges": int(ab_edges),
        "root_maturity": float(cluster_maturity[result["root_cluster"]]),
        "maturity_rank": float(maturity_rank),
        "branch_match": float(branch_match),
    }


def branch_color(name, names):
    if name == TRUNK:
        return TRUNK_COLOR
    return BRANCH_COLORS[names.index(name) % len(BRANCH_COLORS)]


def plot_tree(result, path):
    centers = result["centers"]
    tree, prediction = result["tree"], result["prediction"]
    k = len(centers)
    sizes = np.bincount(result["labels"], minlength=k)
    root = result["root_cluster"]
    long = {(u, v) for _, u, v in tree["long_edges"]}

    # Branch of every cluster, and its mean predicted maturity
    cluster_branch = prediction["cluster_branch"]
    names = sorted({b for b in cluster_branch if b != TRUNK}, key=lambda b: int(b.split("_")[1]))
    colors = [branch_color(b, names) for b in cluster_branch]
    mean_maturity = np.array([prediction["maturity"][result["labels"] == c].mean() for c in range(k)])

    fig, ax = plt.subplots(figsize=(8, 6))
    for _, u, v in result["mst_edges"]:
        dashed = (u, v) in long
        ax.plot(centers[[u, v], 0], centers[[u, v], 1], color="#b5b5b5", lw=1.2, zorder=1,
                linestyle="--" if dashed else "-")

    # Kept clusters are filled; pruned clusters are hollow, outlined in their branch's color
    kept = np.array(tree["kept"])
    marker_size = 60 + 6 * sizes
    ax.scatter(centers[kept, 0], centers[kept, 1], s=marker_size[kept], c=np.array(colors)[kept],
               edgecolor="white", linewidth=2, zorder=2)
    ax.scatter(centers[~kept, 0], centers[~kept, 1], s=marker_size[~kept], facecolor="white",
               edgecolor=np.array(colors)[~kept], linewidth=2, zorder=2)
    ax.scatter(*centers[root, :2], s=marker_size[root] * 1.8, facecolor="none",
               edgecolor=TEXT_COLOR, linewidth=1.5, zorder=3)

    # Mean predicted maturity beside each cluster (skipped when there are too many to read)
    if k <= 40:
        for c in range(k):
            ax.annotate(f"{mean_maturity[c]:.2f}", centers[c, :2], xytext=(7, 5),
                        textcoords="offset points", fontsize=7, color=TEXT_COLOR, zorder=4)

    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=TRUNK_COLOR,
                      markeredgecolor="white", label="trunk")]
    handles += [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=branch_color(b, names),
                       markeredgecolor="white", label=b.replace("_", " ")) for b in names]
    handles += [
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white",
               markeredgecolor=TRUNK_COLOR, markeredgewidth=1.5, label="pruned spur"),
        Line2D([], [], marker="o", linestyle="", markersize=11, markerfacecolor="none",
               markeredgecolor=TEXT_COLOR, label="root cluster"),
    ]
    if long:
        handles.append(Line2D([], [], color="#b5b5b5", linestyle="--", label="low-confidence edge"))
    ax.legend(handles=handles, loc="best", frameon=False, fontsize=8)

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    labels_note = "labels = mean predicted maturity, " if k <= 40 else ""
    ax.set_title(f"Predicted branches over {k} clusters\n"
                 f"({labels_note}point size = cells in cluster)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """
    Pipeline:
        1. Load preprocessed cells
        2. Group cells into clusters with k-means (graph.py)
        3. Connect cluster centers with Kruskal's algorithm (algorithm.py)
        4. Root the tree at the root cell's cluster, prune short spurs and
        trace the lineages (tree.py)
        5. Predict each cell's maturity and branch (predictions.py)
        6. Save the clusters, tree, lineages, predictions and a figure
        7. If true labels are available (synthetic data only), print a sanity
        check of how well the clusters, tree and predictions follow them
    """
    parser = argparse.ArgumentParser(description="Build the minimum spanning tree and predict maturity and branch.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "processed" / "prototype_pca.csv",
                        help="preprocessed cells x PCs CSV (from `uv run preprocess`)")
    parser.add_argument("--cells-per-cluster", type=int, default=20,
                        help="average number of cells per cluster")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root-cell", type=int, default=None,
                        help="row of the root cell (default: root_cell in --metadata)")
    parser.add_argument("--metadata", type=Path, default=DATA_DIR / "prototype" / "metadata.json")
    parser.add_argument("--min-branch-fraction", type=float, default=0.2,
                        help="prune side branches shorter than this fraction of the tree's length (0 = no pruning)")
    parser.add_argument("--min-branch-size", type=float, default=0.1,
                        help="fraction of all cells each side of a split needs for the split to count")
    parser.add_argument("--iqr-factor", type=float, default=1.5,
                        help="flag edges longer than Q3 + this x IQR of edge weights as low confidence")
    parser.add_argument("--labels", type=Path, default=DATA_DIR / "prototype" / "labels.csv",
                        help="true labels for the sanity check; skipped if the file is missing")
    parser.add_argument("--out-dir", type=Path, default=REPO_DIR / "results")
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(f"{args.data} not found. Run `uv run preprocess` first.")
    data = pd.read_csv(args.data, index_col="cell")

    root_cell = args.root_cell
    if root_cell is None:
        root_cell = json.loads(args.metadata.read_text())["root_cell"]

    result = run(data.to_numpy(), args.cells_per_cluster, args.seed, root_cell,
                 args.min_branch_fraction, args.min_branch_size, args.iqr_factor)
    save_results(result, data.index, args.out_dir)
    tree, prediction = result["tree"], result["prediction"]

    sizes = np.bincount(result["labels"])
    print(f"Clustered {len(data)} cells into {len(sizes)} clusters "
          f"(size min/median/max {sizes.min()}/{int(np.median(sizes))}/{sizes.max()})")
    print(f"Minimum spanning tree: {len(result['mst_edges'])} edges, "
          f"{result['n_components']} component(s), "
          f"total weight {sum(w for w, _, _ in result['mst_edges']):.2f}")
    print(f"Root cell {root_cell} is in cluster {result['root_cluster']}")
    print(f"Tree: {len(tree['paths'])} lineage(s) after pruning {tree['kept'].count(False)} cluster(s), "
          f"{len(tree['long_edges'])} low-confidence edge(s)")
    branch_counts = pd.Series(prediction["branch"]).value_counts()
    print(f"Predicted branches: {len(prediction['splits'])} split(s) at cluster(s) {prediction['splits']}; "
          + ", ".join(f"{name} {n}" for name, n in branch_counts.sort_index().items()) + " cells")

    if args.labels.exists():
        true_labels = pd.read_csv(args.labels, index_col="cell").loc[data.index]
        check = label_check(result, true_labels)
        print("Sanity check against true labels:")
        print(f"  root cluster mean maturity: {check['root_maturity']:.2f}")
        print(f"  mean branch purity per cluster: {check['branch_purity']:.2f}")
        print(f"  maturity gap across tree edges: {check['edge_gap']:.3f} "
              f"(random cluster pairs: {check['random_gap']:.3f})")
        print(f"  tree edges joining A and B clusters: {check['ab_edges']}")
        print(f"  predicted vs true maturity (Spearman): {check['maturity_rank']:.2f}")
        print(f"  cells past the true split on a matching predicted branch: {check['branch_match']:.2f}")

    figure = args.out_dir / "figures" / "tree_map.png"
    plot_tree(result, figure)
    print(f"Saved clusters.csv, mst.csv, lineages.csv, predictions.csv and figures/tree_map.png to {args.out_dir}")


if __name__ == "__main__":
    main()
