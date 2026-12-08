import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROTOTYPE_DIR = DATA_DIR / "prototype"
RAW_DIR = DATA_DIR / "raw"

# Gene programs to drive each gene's expression
# 1. trunk - high in immature cells, fades out by the branch point
# 2. maturation - rises with maturity in every cell
# 3. branch_A - rises only after the split, only in branch A
# 4. branch_B - rises only after the split, only in branch B
# 5. constant - genes with no developmental signal
PROGRAMS = ["trunk", "maturation", "branch_A", "branch_B", "constant"]

def simulate_labels(n_cells, branch_point, rng):
    maturity = rng.uniform(0.0, 1.0, size=n_cells)
    branch = np.where(
        maturity < branch_point,
        "trunk",
        rng.choice(["A", "B"], size=n_cells),
    )
    return maturity, branch

def assign_programs(n_genes, rng):
    programs = np.array([PROGRAMS[i % len(PROGRAMS)] for i in range(n_genes)])
    rng.shuffle(programs)
    return programs

def expression_means(maturity, branch, programs, branch_point, rng):
    """Mean expression of every gene in every cell (before noise).

    Each gene has a baseline level and an amplitude. A gene's mean is
    baseline * (1 + amplitude * activity), where activity (0-1) depends on
    the gene's program and the cell's maturity and branch.
    """
    n_genes = len(programs)
    baseline = rng.lognormal(mean=1.0, sigma=0.75, size=n_genes)
    amplitude = rng.uniform(2.0, 6.0, size=n_genes)

    # Progress along a branch after the split, 0 at the branch point and 1 at
    # full maturity. Trunk cells have 0 progress on both branches.
    branch_progress = np.clip(
        (maturity - branch_point) / (1.0 - branch_point), 0.0, 1.0
    )

    activity_by_program = {
        "trunk": np.clip(1.0 - maturity / branch_point, 0.0, 1.0),
        "maturation": maturity,
        "branch_A": np.where(branch == "A", branch_progress, 0.0),
        "branch_B": np.where(branch == "B", branch_progress, 0.0),
        "constant": np.zeros_like(maturity),
    }

    activity = np.column_stack([activity_by_program[p] for p in programs])
    return baseline * (1.0 + amplitude * activity)

# Randomly sample around mean expressions
def sample_counts(means, dispersion, library_size_log_sd, dropout_rate, rng):
    # Scale each cell by library size - mimic differences in molecules per cell
    n_cells = means.shape[0]
    library_size = rng.lognormal(mean=0.0, sigma=library_size_log_sd, size=(n_cells, 1))
    mu = means * library_size

    # Add extra noise
    gamma_rates = rng.gamma(shape=1.0 / dispersion, scale=mu * dispersion)
    counts = rng.poisson(gamma_rates)

    # Mimic dropout
    dropout_prob = dropout_rate * np.exp(-mu / 5.0)
    counts[rng.uniform(size=counts.shape) < dropout_prob] = 0
    return counts


def write_outputs(out_dir, counts, maturity, branch, programs, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_ids = pd.Index([f"cell_{i:04d}" for i in range(counts.shape[0])], name="cell")
    gene_ids = [f"gene_{j:03d}" for j in range(counts.shape[1])]

    counts_df = pd.DataFrame(counts, index=cell_ids, columns=gene_ids)
    counts_df.to_csv(out_dir / "counts.csv")

    labels_df = pd.DataFrame(
        {"true_maturity": maturity, "true_branch": branch}, index=cell_ids
    )
    labels_df.to_csv(out_dir / "labels.csv", float_format="%.6f")

    metadata["gene_programs"] = dict(zip(gene_ids, programs.tolist()))
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

# Generate prototype dataset
def generate_prototype(n_cells=500, n_genes=100, branch_point=0.4, dispersion=0.2, library_size_log_sd=0.3, dropout_rate=0.3, seed=0):
    rng = np.random.default_rng(seed)
    maturity, branch = simulate_labels(n_cells, branch_point, rng)
    programs = assign_programs(n_genes, rng)
    means = expression_means(maturity, branch, programs, branch_point, rng)
    counts = sample_counts(means, dispersion, library_size_log_sd, dropout_rate, rng)

    metadata = {
        "n_cells": n_cells,
        "n_genes": n_genes,
        "branch_point": branch_point,
        "dispersion": dispersion,
        "library_size_log_sd": library_size_log_sd,
        "dropout_rate": dropout_rate,
        "seed": seed,
        # Row index of the least mature cell as the root input
        "root_cell": int(np.argmin(maturity)),
    }
    return counts, maturity, branch, programs, metadata

def download_paul15(out_dir=RAW_DIR):
    # Imported here so the prototype can be generated without loading scanpy.
    import anndata as ad
    import scanpy as sc

    out_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.datasetdir = out_dir
    adata = sc.datasets.paul15()

    out_path = out_dir / "paul15.h5ad"
    with ad.settings.override(allow_write_nullable_strings=True):
        adata.write_h5ad(out_path)
    return adata, out_path


def run_prototype(out_dir=PROTOTYPE_DIR, **settings):
    counts, maturity, branch, programs, metadata = generate_prototype(**settings)
    write_outputs(out_dir, counts, maturity, branch, programs, metadata)

    n_trunk, n_a, n_b = (int((branch == b).sum()) for b in ["trunk", "A", "B"])
    print(f"Prototype: wrote {counts.shape[0]} cells x {counts.shape[1]} genes to {out_dir}")
    print(f"  trunk: {n_trunk}, branch A: {n_a}, branch B: {n_b}")
    print(f"  zero fraction: {(counts == 0).mean():.2f}, root cell: {metadata['root_cell']}")

# Helper for command line function to download paul-15 dataset (paul15_main)
def run_paul15(out_dir=RAW_DIR):
    adata, out_path = download_paul15(out_dir)
    print(f"Paul15: wrote {adata.n_obs} cells x {adata.n_vars} genes to {out_path}")
    print(f"  clusters: {adata.obs['paul15_clusters'].nunique()}, root cell: {adata.uns['iroot']}")


def prototype_main():
    parser = argparse.ArgumentParser(description="Generate the synthetic prototype dataset.")
    parser.add_argument("--n-cells", type=int, default=500)
    parser.add_argument("--n-genes", type=int, default=100)
    parser.add_argument("--branch-point", type=float, default=0.4,
                        help="fraction of developmental time before the split")
    parser.add_argument("--dropout-rate", type=float, default=0.3,
                        help="maximum chance a count is zeroed out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=PROTOTYPE_DIR)
    args = parser.parse_args()

    run_prototype(
        out_dir=args.out_dir,
        n_cells=args.n_cells,
        n_genes=args.n_genes,
        branch_point=args.branch_point,
        dropout_rate=args.dropout_rate,
        seed=args.seed,
    )

# Command line entry point to download the paul-15 dataset
def paul15_main():
    parser = argparse.ArgumentParser(description="Download the Paul15 dataset.")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    run_paul15(args.out_dir)

# Command line entry point to generate prototype dataset and download the real one
def main():
    argparse.ArgumentParser(description="Generate the prototype dataset and download Paul15").parse_args()
    run_prototype()
    run_paul15()

if __name__ == "__main__":
    main()
