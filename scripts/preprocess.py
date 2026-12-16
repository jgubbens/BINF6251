import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET_SUM = 10_000


def normalize_total(counts, target_sum=TARGET_SUM):
    """Scale each cell (row) so its counts sum to target_sum."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        empty = np.flatnonzero(totals[:, 0] <= 0).tolist()
        raise ValueError(f"cells with no counts cannot be normalized: rows {empty}")
    return counts / totals * target_sum


def log_transform(X):
    """Natural log of 1 + x, which keeps zeros at zero."""
    return np.log1p(X)


def run_pca(X, n_pcs, seed=0):
    """Project cells onto the top n_pcs principal components.

    Returns (scores, explained), where scores has shape (n_cells, n_pcs)
    and explained is the fraction of variance each component captures.
    """
    max_pcs = min(X.shape)
    if not 1 <= n_pcs <= max_pcs:
        raise ValueError(f"n_pcs must be between 1 and {max_pcs}, got {n_pcs}")
    pca = PCA(n_components=n_pcs, svd_solver="full", random_state=seed)
    scores = pca.fit_transform(X)
    return scores, pca.explained_variance_ratio_


def preprocess(counts, n_pcs=10):
    """Normalize, log-transform and PCA-reduce a count matrix."""
    X = log_transform(normalize_total(counts))
    return run_pca(X, n_pcs)


def main():
    """Preprocess raw counts into the space used for clustering.

    Steps, applied to a cells x genes count matrix:
        1. Normalize each cell by its total count, scaled to 10,000. This removes
        differences in how many molecules were captured per cell, so cells are
        compared by the *proportions* of their genes rather than raw totals.
        2. Log-transform with log(1 + x), so a few very highly expressed genes do
        not dominate the distances.
        3. Reduce to the top principal components (PCA). This keeps the main
        patterns of variation and drops much of the gene-level noise.

    Input (default): data/prototype/counts.csv
    Output (default): data/processed/prototype_pca.csv, cells x PCs
    """
    parser = argparse.ArgumentParser(description="Normalize, log-transform and PCA-reduce counts.")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "prototype" / "counts.csv",
                        help="cells x genes counts CSV with a 'cell' index column")
    parser.add_argument("--output", type=Path,
                        default=DATA_DIR / "processed" / "prototype_pca.csv")
    parser.add_argument("--n-pcs", type=int, default=10,
                        help="number of principal components to keep")
    args = parser.parse_args()

    counts = pd.read_csv(args.input, index_col="cell")
    scores, explained = preprocess(counts.to_numpy(), args.n_pcs)

    pcs = pd.DataFrame(
        scores,
        index=counts.index,
        columns=[f"PC{i + 1}" for i in range(args.n_pcs)],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pcs.to_csv(args.output, float_format="%.6f")

    print(f"Preprocessed {counts.shape[0]} cells x {counts.shape[1]} genes -> {args.n_pcs} PCs, saved to {args.output}")
    print(f"  variance explained: PC1 {explained[0]:.1%}, top {args.n_pcs} PCs {explained.sum():.1%}")


if __name__ == "__main__":
    main()
