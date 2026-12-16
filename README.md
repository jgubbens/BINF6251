# Project Overview

This project applies Kruskal's minimum spanning tree algorithm to identify the order in which cells mature and where cell lineages split using single-cell gene expression.

The pipeline:

1. **Preprocess.** Scale each cell to 10,000 total counts, log-transform with log(1 + x), and reduce to the top principal components (PCs).
2. **Cluster.** Group cells with k-means into clusters of about `--cells-per-cluster` cells each ([src/graph.py](src/graph.py)).
3. **Build the tree.** Connect the cluster centers with Kruskal's algorithm, using Euclidean distance as the edge weight ([src/algorithm.py](src/algorithm.py)).
4. **Root and prune.** Root the tree at the cluster that holds a given root cell, and prune short side branches. Mark unusually long edges as low confidence, and trace each lineage from the root to its end ([src/tree.py](src/tree.py)).
5. **Predict.** Give each cell a maturity from 0 to 1, based on its distance from the root along the tree. Also give each cell a branch: `trunk` before the first real split, and `branch_1`, `branch_2`, ... after it ([src/predictions.py](src/predictions.py)).

The project uses two datasets:

- **Prototype (synthetic).** 500 simulated cells and 100 genes. One population splits into two branches (A and B) at 40% of maturity. Every cell has a true maturity and branch, so the predictions can be scored.
- **Paul15 (real).** 2,730 mouse myeloid progenitor cells from Paul et al. (2015), loaded with `scanpy.datasets.paul15()`. There are no true maturity values, so the test is whether the authors' red-cell and white-cell clusters end up on different predicted branches.

## Results

| Dataset | Measure | Target | Result |
|---|---|---|---|
| Prototype | Predicted vs true maturity (Spearman) | ≥ 0.80* | 0.77 mean with the defaults; 0.88 with the best settings (5 PCs, 80 cells per cluster) |
| Prototype | Clusters on the correct branch | ≥ 0.80* | 0.80 mean with the defaults; 0.89 with the best settings |
| Paul15 | Red/white author cluster pairs on different branches | ≥ 0.80 | 0.90 with the defaults (10 PCs, 20 cells per cluster, seed 0) |

\*The proposal set a target of 90% for the prototype. The benchmark uses 80%.

The prototype scores are means over 9 runs: 3 simulated datasets × 3 k-means seeds. Full results are in [results/benchmarks/](results/benchmarks/), and [results/figures/benchmark_scores.png](results/figures/benchmark_scores.png) plots them. The Paul15 analysis is in [notebooks/paul15.ipynb](notebooks/paul15.ipynb).

# Installation and Setup

Requirements: Python 3.11 or later, and [uv](https://docs.astral.sh/uv/).

To set up the environment:

```bash
uv sync
```

To get the data:

```bash
uv run get-data    # simulates the prototype into data/prototype/ and downloads Paul15 to data/raw/paul15.h5ad
```

Run the tests:

```bash
uv run pytest
```

# Quick Start

## Demo run:

Run the full pipeline on the prototype:

```bash
uv run generate-prototype   # data/prototype/{counts.csv, labels.csv, metadata.json}
uv run preprocess           # data/processed/prototype_pca.csv (10 PCs)
uv run kruskal              # builds the tree, predicts, and writes the results/ files below
```

This pipeline will create the following outputs (written to `results/`):

| File | Contents |
|---|---|
| `clusters.csv` | Cluster number for each cell |
| `mst.csv` | Tree edges (`u`, `v`, `weight`), with `low_confidence` for unusually long edges |
| `lineages.csv` | One row per lineage: the branch it ends on, its length, and its clusters from the root to the end |
| `predictions.csv` | Predicted maturity and branch for each cell |
| `figures/tree_map.png` | Cluster centers on PC1 and PC2, colored by branch |

To run on Paul15, open [notebooks/paul15.ipynb](notebooks/paul15.ipynb) and run all cells. The notebook writes `results/paul15_predictions.csv` and the `paul15` figures.

# Usage and Options

### `uv run generate-prototype`

| Option | Default | Description |
|---|---|---|
| `--n-cells` | 500 | Number of simulated cells |
| `--n-genes` | 100 | Number of simulated genes |
| `--branch-point` | 0.4 | Fraction of maturity before the split into branches A and B |
| `--dropout-rate` | 0.3 | Highest chance that a count is set to zero |
| `--seed` | 0 | Random seed |
| `--out-dir` | `data/prototype` | Output folder |

### `uv run preprocess`

| Option | Default | Description |
|---|---|---|
| `--input` | `data/prototype/counts.csv` | Cells × genes count CSV with a `cell` index column |
| `--output` | `data/processed/prototype_pca.csv` | Cells × PCs output CSV |
| `--n-pcs` | 10 | Number of principal components to keep |

### `uv run kruskal`

| Option | Default | Description |
|---|---|---|
| `--data` | `data/processed/prototype_pca.csv` | Preprocessed cells × PCs CSV |
| `--cells-per-cluster` | 20 | Average number of cells per k-means cluster |
| `--seed` | 0 | k-means seed |
| `--root-cell` | from `--metadata` | Row of the root (least mature) cell |
| `--metadata` | `data/prototype/metadata.json` | JSON file with `root_cell`, used when `--root-cell` isn't given |
| `--min-branch-fraction` | 0.2 | Prune side branches shorter than this fraction of the tree's length (0 = no pruning) |
| `--min-branch-size` | 0.1 | Fraction of all cells that each side of a split needs for the split to count |
| `--iqr-factor` | 1.5 | Mark edges longer than Q3 + this × IQR of the edge weights as low confidence |
| `--labels` | `data/prototype/labels.csv` | True labels for the sanity check. The check is skipped if the file doesn't exist |
| `--out-dir` | `results` | Output folder |

Example with the best prototype settings from the benchmark:

```bash
uv run preprocess --n-pcs 5
uv run kruskal --cells-per-cluster 80
```

### `uv run benchmarks`

Each option takes one or more values, and every combination is run.

| Option | Default |
|---|---|
| `--data-seeds` | 0 1 2 |
| `--n-pcs` | 2 5 10 20 |
| `--cells-per-cluster` | 5 10 20 40 80 |
| `--seeds` (k-means) | 0 1 2 |
| `--min-branch-fraction` | 0.0 0.1 0.2 0.3 |
| `--min-branch-size` | 0.05 0.1 0.2 |
| `--out-dir` | `results` |

# Limitations and Assumptions

**Assumptions**

- Development forms a tree, where lineages split and do not merge again
- Gene expression changes gradually as cells mature
- The root cell given is one of the least mature cells
- Counts are complete enough that normalization, log-transform and PCA keep the developmental signal

**Limitations**

- The default settings are not optimal for the Paul15 dataset. The defaults (10 PCs, 20 cells per cluster) were decided before the benchmark was run. On the prototype, they average a maturity score of 0.77, and only 2 of 9 runs meet the 80% target. The settings were 5 PCs with 80 cells per cluster, which averaged 0.88 with 8 of 9 runs meeting the target. The defaults were kept so that the Paul15 result is not tuned from the same data it is scored on.
- Results depend on the settings and the k-means seed. On the Paul15 dataset, the red/white score ranges from 0.44 to 0.89 across the sweep (mean over 3 seeds), depending on the number of PCs and cells per cluster. To get a real picture of the results, a sweep is necessary, as a single run can over or under-split.
- Maturity is ranked relatively rather than being a real time. Maturity is considered the distance from the root along the tree, scaled from 0 to 1. As a result, values can't be compared across datasets or runs.
- Maturity on Paul15 is not scored, as there are no ground truth labels.
- Kruskal's algorithm will always connect all nodes, even if the data contains unrelated populations. These edges are marked low confidence but not removed.
