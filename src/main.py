import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from src.algorithm import kruskal
from src.graph import build_graph

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"

def run(X, cells_per_cluster, seed, root_cell):
    if not 0 <= root_cell < len(X):
        raise ValueError(f"root cell {root_cell} is outside 0..{len(X) - 1}")
    labels, centers, edges = build_graph(X, cells_per_cluster, seed)
    mst_edges, n_components = kruskal(len(centers), edges)
    return {
        "labels": labels,
        "centers": centers,
        "mst_edges": mst_edges,
        "n_components": n_components,
        "root_cluster": int(labels[root_cell]),
    }


def save_results(result, cell_ids, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"cluster": result["labels"]}, index=cell_ids).to_csv(out_dir / "clusters.csv")
    mst = pd.DataFrame(result["mst_edges"], columns=["weight", "u", "v"])[["u", "v", "weight"]]
    mst.to_csv(out_dir / "mst.csv", index=False, float_format="%.6f")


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

    return {
        "cluster_maturity": cluster_maturity,
        "branch_purity": float(np.mean(purity)),
        "edge_gap": float(np.mean(edge_gap)) if edge_gap else 0.0,
        "random_gap": float(random_gap.mean()) if len(random_gap) else 0.0,
        "ab_edges": int(ab_edges),
        "root_maturity": float(cluster_maturity[result["root_cluster"]]),
    }


def plot_tree(result, path, cluster_maturity=None):
    centers = result["centers"]
    sizes = np.bincount(result["labels"], minlength=len(centers))
    root = result["root_cluster"]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for _, u, v in result["mst_edges"]:
        ax.plot(centers[[u, v], 0], centers[[u, v], 1], color="0.6", lw=1.2, zorder=1)

    color = cluster_maturity if cluster_maturity is not None else "tab:blue"
    points = ax.scatter(centers[:, 0], centers[:, 1], s=20 + 4 * sizes, c=color,
                        cmap="viridis", vmin=0, vmax=1, edgecolor="white", zorder=2)
    ax.scatter(*centers[root, :2], s=20 + 4 * sizes[root], facecolor="none",
               edgecolor="red", lw=2, zorder=3, label="root cluster")
    if cluster_maturity is not None:
        fig.colorbar(points, ax=ax, label="mean true maturity")

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Minimum spanning tree over {len(centers)} clusters "
                 "(point size = cells in cluster)")
    ax.legend(loc="best")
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
        4. Save the clusters, the tree, and a figure of the tree
        5. If true labels are available (synthetic data only), print a sanity
        check of how well clusters and tree edges follow them
    """
    parser = argparse.ArgumentParser(description="Cluster cells and build the minimum spanning tree.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "processed" / "prototype_pca.csv",
                        help="preprocessed cells x PCs CSV (from `uv run preprocess`)")
    parser.add_argument("--cells-per-cluster", type=int, default=20,
                        help="average number of cells per cluster")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root-cell", type=int, default=None,
                        help="row of the root cell (default: root_cell in --metadata)")
    parser.add_argument("--metadata", type=Path, default=DATA_DIR / "prototype" / "metadata.json")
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

    result = run(data.to_numpy(), args.cells_per_cluster, args.seed, root_cell)
    save_results(result, data.index, args.out_dir)

    sizes = np.bincount(result["labels"])
    print(f"Clustered {len(data)} cells into {len(sizes)} clusters "
          f"(size min/median/max {sizes.min()}/{int(np.median(sizes))}/{sizes.max()})")
    print(f"Minimum spanning tree: {len(result['mst_edges'])} edges, "
          f"{result['n_components']} component(s), "
          f"total weight {sum(w for w, _, _ in result['mst_edges']):.2f}")
    print(f"Root cell {root_cell} is in cluster {result['root_cluster']}")

    check = None
    if args.labels.exists():
        true_labels = pd.read_csv(args.labels, index_col="cell").loc[data.index]
        check = label_check(result, true_labels)
        print("Sanity check against true labels:")
        print(f"  root cluster mean maturity: {check['root_maturity']:.2f}")
        print(f"  mean branch purity per cluster: {check['branch_purity']:.2f}")
        print(f"  maturity gap across tree edges: {check['edge_gap']:.3f} "
              f"(random cluster pairs: {check['random_gap']:.3f})")
        print(f"  tree edges joining A and B clusters: {check['ab_edges']}")

    figure = args.out_dir / "figures" / "tree_map.png"
    plot_tree(result, figure, check["cluster_maturity"] if check else None)
    print(f"Saved {args.out_dir / 'clusters.csv'}, {args.out_dir / 'mst.csv'} and {figure}")


if __name__ == "__main__":
    main()
