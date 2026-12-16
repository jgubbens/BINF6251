import argparse
import itertools
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from scripts.get_data import generate_prototype
from scripts.preprocess import preprocess
from src.algorithm import kruskal
from src.graph import build_graph
from src.predictions import TRUNK, predict
from src.tree import build_tree

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"

# Settings used by `uv run kruskal`, shown in the figure and marked in the summary
DEFAULTS = {"n_pcs": 10, "cells_per_cluster": 20, "min_branch_fraction": 0.2, "min_branch_size": 0.1}
SETTINGS = ["n_pcs", "cells_per_cluster", "min_branch_fraction", "min_branch_size"]
SCORES = ["maturity_score", "branch_accuracy_cells", "branch_accuracy_clusters", "n_branches", "n_lineages"]
TARGET = 0.8  # success criterion 1, lowered from the proposal's 90%

# Line colors for the figure, one per number of PCs, in a fixed order
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_COLOR = "#1a1a1a"
GRID_COLOR = "#e5e5e5"


def maturity_score(predicted, true):
    """Spearman correlation between predicted and true maturity (1 = same order)."""
    return float(pd.Series(predicted).corr(pd.Series(true), method="spearman"))


def branch_mapping(predicted, true):
    """Match each predicted branch to a true branch.

    The trunk is matched to the trunk. Every other predicted branch is
    matched to the true branch (A or B) that most of its cells are on,
    ignoring cells that are truly on the trunk. A predicted branch with no
    cells past the true split is matched to the trunk.
    """
    predicted = np.asarray(predicted, dtype=object)
    true = np.asarray(true, dtype=object)
    mapping = {TRUNK: TRUNK}
    for name in set(predicted) - {TRUNK}:
        on_branch = true[(predicted == name) & (true != TRUNK)]
        if len(on_branch) == 0:
            mapping[name] = TRUNK
        else:
            values, counts = np.unique(on_branch, return_counts=True)
            mapping[name] = values[counts.argmax()]
    return mapping


def branch_scores(predicted, true, labels):
    """Fraction of cells, and of clusters, placed on the right branch.

    Predicted branches are matched to true ones with branch_mapping(). A cell
    is right if its matched branch (trunk, A or B) is its true branch. A
    cluster is right if its matched branch is the true branch of most of its
    cells; this is the measure in the proposal's success criterion.

    Returns (cell_accuracy, cluster_accuracy).
    """
    predicted = np.asarray(predicted, dtype=object)
    true = np.asarray(true, dtype=object)
    labels = np.asarray(labels)
    mapping = branch_mapping(predicted, true)
    matched = np.array([mapping[p] for p in predicted], dtype=object)
    cell_accuracy = float(np.mean(matched == true))

    clusters = np.unique(labels)
    right = 0
    for c in clusters:
        in_cluster = labels == c
        values, counts = np.unique(true[in_cluster], return_counts=True)
        right += matched[in_cluster][0] == values[counts.argmax()]
    return cell_accuracy, float(right / len(clusters))


def score_run(X, labels, centers, mst_edges, root_cluster, true_maturity, true_branch,
              min_branch_fraction, min_branch_size):
    """Root and prune one tree, predict, and score the predictions against the truth."""
    tree = build_tree(len(centers), mst_edges, root_cluster, min_branch_fraction=min_branch_fraction)
    prediction = predict(X, labels, centers, tree, min_branch_size)
    cell_accuracy, cluster_accuracy = branch_scores(prediction["branch"], true_branch, labels)
    return {
        "maturity_score": maturity_score(prediction["maturity"], true_maturity),
        "branch_accuracy_cells": cell_accuracy,
        "branch_accuracy_clusters": cluster_accuracy,
        "n_branches": len(set(prediction["branch"]) - {TRUNK}),
        "n_lineages": len(tree["paths"]),
        "n_pruned": tree["kept"].count(False),
        "n_long_edges": len(tree["long_edges"]),
    }


def run_grid(data_seeds, n_pcs_values, cells_per_cluster_values, seeds,
             min_branch_fractions, min_branch_sizes):
    """Score every combination of settings on prototype datasets.

    Each data seed generates a new prototype dataset (seed 0 is the one in
    data/prototype). Clustering is the slow step, so it runs once for each
    dataset, number of PCs, cells per cluster and clustering seed, and the
    pruning and branch settings are all scored on that same tree.
    """
    rows = []
    for data_seed in data_seeds:
        counts, true_maturity, true_branch, _, metadata = generate_prototype(seed=data_seed)
        root_cell = metadata["root_cell"]
        for n_pcs in n_pcs_values:
            X, _ = preprocess(counts, n_pcs)
            for cells_per_cluster, seed in itertools.product(cells_per_cluster_values, seeds):
                labels, centers, edges = build_graph(X, cells_per_cluster, seed)
                mst_edges, _ = kruskal(len(centers), edges)
                root_cluster = int(labels[root_cell])
                for fraction, size in itertools.product(min_branch_fractions, min_branch_sizes):
                    scores = score_run(X, labels, centers, mst_edges, root_cluster,
                                       true_maturity, true_branch, fraction, size)
                    rows.append({
                        "data_seed": data_seed,
                        "n_pcs": n_pcs,
                        "cells_per_cluster": cells_per_cluster,
                        "seed": seed,
                        "min_branch_fraction": fraction,
                        "min_branch_size": size,
                        "n_clusters": len(centers),
                        **scores,
                    })
    return pd.DataFrame(rows)


def summarize(runs):
    """Mean and standard deviation of each score for every combination of settings,
    across datasets and clustering seeds, with how often both scores reach the target."""
    runs = runs.assign(meets_target=(runs["maturity_score"] >= TARGET)
                       & (runs["branch_accuracy_clusters"] >= TARGET))
    grouped = runs.groupby(SETTINGS)
    summary = grouped[SCORES].agg(["mean", "std"])
    summary.columns = [f"{score}_{stat}" for score, stat in summary.columns]
    summary["runs"] = grouped.size()
    summary["meets_target"] = grouped["meets_target"].mean()
    summary = summary.reset_index()
    summary["is_default"] = np.all([summary[s] == v for s, v in DEFAULTS.items()], axis=0)
    # Rank by the weaker of the two mean scores, since both must reach the target
    summary["worst_mean_score"] = summary[["maturity_score_mean", "branch_accuracy_clusters_mean"]].min(axis=1)
    return summary.sort_values("worst_mean_score", ascending=False, ignore_index=True)


def plot_scores(runs, path):
    """Both scores against cells per cluster, one line per number of PCs,
    at the default pruning and branch settings. One panel per score."""
    at_defaults = runs[(runs["min_branch_fraction"] == DEFAULTS["min_branch_fraction"])
                       & (runs["min_branch_size"] == DEFAULTS["min_branch_size"])]
    if at_defaults.empty:
        return False
    means = at_defaults.groupby(["n_pcs", "cells_per_cluster"])[
        ["maturity_score", "branch_accuracy_clusters"]].mean().reset_index()
    panels = [("maturity_score", "Maturity order (Spearman)"),
              ("branch_accuracy_clusters", "Clusters on the right branch")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (score, title) in zip(axes, panels):
        for i, n_pcs in enumerate(sorted(means["n_pcs"].unique())):
            line = means[means["n_pcs"] == n_pcs]
            ax.plot(line["cells_per_cluster"], line[score], color=SERIES_COLORS[i % len(SERIES_COLORS)],
                    lw=2, marker="o", markersize=6, markeredgecolor="white", label=f"{n_pcs} PCs")
        ax.axhline(TARGET, color=TEXT_COLOR, lw=1, linestyle="--", zorder=0)
        ax.annotate(f"target {TARGET:.0%}", (0, TARGET), xycoords=("axes fraction", "data"),
                    xytext=(4, 4), textcoords="offset points", ha="left", fontsize=8, color=TEXT_COLOR)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(means["cells_per_cluster"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Cells per cluster")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color=GRID_COLOR)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Score (mean over datasets and seeds)")
    axes[0].set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Prototype benchmark (pruning fraction {DEFAULTS['min_branch_fraction']}, "
                 f"branch size {DEFAULTS['min_branch_size']})", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    """Score the pipeline on prototype data over a grid of settings.

    Every combination of settings is run on every prototype dataset and
    clustering seed, and every result is saved, so settings for Paul15 are
    chosen from the prototype data only.

    Outputs (in --out-dir):
        benchmarks/prototype_runs.csv     one row per run
        benchmarks/prototype_summary.csv  one row per combination of settings, best first
        figures/benchmark_scores.png      both scores against cells per cluster
    """
    parser = argparse.ArgumentParser(description="Score the pipeline on prototype data over a grid of settings.")
    parser.add_argument("--data-seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="seeds for generating prototype datasets (0 is data/prototype)")
    parser.add_argument("--n-pcs", type=int, nargs="+", default=[2, 5, 10, 20])
    parser.add_argument("--cells-per-cluster", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="k-means seeds")
    parser.add_argument("--min-branch-fraction", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    parser.add_argument("--min-branch-size", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    n_runs = (len(args.data_seeds) * len(args.n_pcs) * len(args.cells_per_cluster) * len(args.seeds)
              * len(args.min_branch_fraction) * len(args.min_branch_size))
    print(f"Scoring {n_runs} runs...")
    start = time.perf_counter()
    runs = run_grid(args.data_seeds, args.n_pcs, args.cells_per_cluster, args.seeds,
                    args.min_branch_fraction, args.min_branch_size)
    summary = summarize(runs)

    bench_dir = args.out_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(bench_dir / "prototype_runs.csv", index=False, float_format="%.4f")
    summary.to_csv(bench_dir / "prototype_summary.csv", index=False, float_format="%.4f")
    figure = args.out_dir / "figures" / "benchmark_scores.png"
    plotted = plot_scores(runs, figure)
    print(f"Done in {time.perf_counter() - start:.0f}s")

    columns = SETTINGS + ["maturity_score_mean", "branch_accuracy_clusters_mean",
                          "n_branches_mean", "meets_target"]
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(f"\nBest 10 of {len(summary)} settings (ranked by the weaker of the two mean scores):")
        print(summary[columns].head(10).to_string(index=False))
        default = summary[summary["is_default"]]
        if not default.empty:
            rank = default.index[0] + 1
            print(f"\nDefault settings (rank {rank}):")
            print(default[columns].to_string(index=False))
    print(f"\nRuns meeting both {TARGET:.0%} targets: {((runs['maturity_score'] >= TARGET) & (runs['branch_accuracy_clusters'] >= TARGET)).mean():.1%}")

    saved = [bench_dir / "prototype_runs.csv", bench_dir / "prototype_summary.csv"] + ([figure] if plotted else [])
    print("Saved " + ", ".join(str(p.relative_to(args.out_dir)) for p in saved) + f" to {args.out_dir}")


if __name__ == "__main__":
    main()
