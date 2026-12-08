# Project Snapshot

## Recap of Project

### Research Question
Can Kruskal's algorithm predict the order in which cells mature using only gene expression profiles?

### Algorithm
I will use Kruskal's algorithm, a graph algorithm used to build a minimum spanning tree (MST). Cells will be grouped into clusters with similar attributes. Each cluster will be treated as a node in the tree, while edge weights will represent the distance between clusters. The root of the tree will mark the beginning of development, with paths from the root downward representing cell lineage.

### Data
For my prototype dataset, I will simulate single-cell counts in which one cell population splits into two as it matures. Since data is synthetic, each cell will have true maturity and branch labels.

For my main dataset, I will use mouse blood cell progenitors, loaded with ```scanpy.datasets.paul15()```. This dataset contains gene expression data for over 2000 cells, but has no ground truth maturity labels.

# Implementation Progress

The pipeline currently runs from raw data to a minimum spanning tree over cell clusters. The steps after the tree is built (rooting it, tracing lineage paths, and predicting each cell's maturity) are not implemented yet.

| File | Plan | Status |
| --- | --- | --- |
| `scripts/get_data.py` | Download the full dataset and generate prototype data | Complete. Generates the synthetic dataset and downloads Paul15. |
| `scripts/preprocess.py` | Normalize and preprocess the raw data | Partial. Normalization, log transform and PCA work on the prototype data. Reading Paul15 and removing its contaminated cells are not done. |
| `src/algorithm.py` | Kruskal's algorithm and union-find | Complete and tested. |
| `src/graph.py` | Cluster centers and distance graph | Complete. k-means clustering, cluster centers, and pairwise edges. |
| `src/main.py` | Main project running script | Partial. Runs clustering and Kruskal's algorithm, saves the clusters, tree and a figure, and prints a sanity check against the true labels. Does not yet root the tree or predict maturity. |
| `src/tree.py` | Tree building, traversal, lineage paths | Not started. |
| `src/predictions.py` | Placing cells on the tree and predicting development time | Not started. |
| `scripts/run_benchmarks.py` | Generate all tables and figures | Not started. |
| `tests/test_algorithm.py` | Automated tests (from the Part 2 testing plan) | 34 tests, including the 7-node validation example. Preprocessing tests are not written yet. |

Each script can be run as a command through uv (defined in `pyproject.toml`):

| Command | What it does |
| --- | --- |
| `uv run get-data` | Generates the prototype dataset and downloads Paul15 |
| `uv run generate-prototype` | Generates only the prototype dataset (size, branch point, dropout and seed can be changed) |
| `uv run download-paul15` | Downloads only Paul15 |
| `uv run preprocess` | Normalizes, log-transforms and PCA-reduces the prototype counts |
| `uv run kruskal` | Clusters cells, builds the minimum spanning tree, and saves the results |
| `uv run pytest` | Runs the automated tests |

## Deviations from the plan

- **Clustering method.** The plan did not say how cells would be grouped. I used k-means, with the number of clusters set to the number of cells divided by the cells-per-cluster input. k-means does not produce equal-sized clusters, so cells-per-cluster is the *average* cluster size.
- **Principal Component Analysis (PCA) added to preprocessing.** Clustering and distances are computed on the top principal components of the normalized, log-transformed data rather than on all genes. This adds a new setting, the number of PCs (default 10).
- **Prototype data format.** The proposal said the prototype data would be in the same format as the main dataset. The prototype is stored as plain CSV files (`counts.csv`, `labels.csv`) plus `metadata.json` so it is easy to read and inspect, while Paul15 is stored as an AnnData `.h5ad` file.
- **Repository layout.** The reports are `CONCEPT.md` and `IMPLEMENTATION.md` in the repository root instead of `docs/PSEUDOCODE.md` and `docs/PROGRESS.md`. A `tests/` folder was added. There is currently no `README.md`.
- **Output figure.** The planned `tree_map.png` labels clusters by predicted maturity. Since maturity is not predicted yet, the current figure colors clusters by their mean *true* maturity instead.
- **Complexity.** Part 2 stated Kruskal's algorithm runs in O(n log n). With an edge between every pair of k clusters there are k(k-1)/2 edges, and sorting them takes O(k² log k) time.

# Prototype Demo Description

## Running a Prototype Demo

Run the following in the command line:
```
uv sync                # install dependencies
uv run preprocess      # normalize, log-transform and PCA-reduce the prototype counts
uv run kruskal         # cluster cells, build the MST, save results
```

The prototype data is stored in `data/prototype/`. It can be regenerated with `uv run generate-prototype`. `uv run kruskal` accepts `--cells-per-cluster` (default 20), `--seed` (default 0) and `--root-cell` (default: the root cell stored in `data/prototype/metadata.json`).

### Input

| File | Used by | Contents |
| --- | --- | --- |
| `data/prototype/counts.csv` | `preprocess` | 500 cells × 100 genes of raw counts |
| `data/processed/prototype_pca.csv` | `kruskal` | 500 cells × 10 PCs, written by `preprocess` |
| `data/prototype/metadata.json` | `kruskal` | Generation settings and the root cell (row 269) |
| `data/prototype/labels.csv` | `kruskal` | True maturity and branch of each cell, used only for the sanity check |

### Output

| File | Contents |
| --- | --- |
| `results/clusters.csv` | The cluster each cell was assigned to |
| `results/mst.csv` | One row per tree edge: the two clusters it joins and its weight (distance) |
| `results/figures/tree_map.png` | Cluster centers on PC1/PC2 with the tree edges drawn between them, colored by mean true maturity, with the root cluster circled |

### Example Output

Console output of `uv run kruskal` with the default settings:

```
Clustered 500 cells into 25 clusters (size min/median/max 3/19/39)
Minimum spanning tree: 24 edges, 1 component(s), total weight 149.63
Root cell 269 is in cluster 5
Sanity check against true labels:
  root cluster mean maturity: 0.09
  mean branch purity per cluster: 0.89
  maturity gap across tree edges: 0.089 (random cluster pairs: 0.308)
  tree edges joining A and B clusters: 1
Saved results/clusters.csv, results/mst.csv and results/figures/tree_map.png
```

![Minimum spanning tree over the prototype clusters](results/figures/tree_map.png)

In the figure, the root cluster sits on the right at low maturity. Moving left along the tree, mean maturity increases, and the tree splits into two arms that end in the most mature clusters at the upper left and lower left. This is the one-trunk, two-branch shape the prototype data was generated with.

# Data Documentation

## Test Data

**Prototype (synthetic) dataset** - Generated by `scripts/get_data.py`

- 500 cells and 100 genes, where each cell is given a true maturity drawn uniformly between 0 and 1.
- Cells with maturity below 0.4 belong to the trunk, while cells above 0.4 are randomly assigned to branch A or branch B. The default run gives 178 trunk, 168 branch A and 154 branch B cells.
- Each gene follows one of five programs (20 genes each): 
    - High in immature cells and fading by the branch point
    - Rising with maturity in all cells
    - Rising only on branch A after the split
    - Rising only on branch B after the split
    - Constant
- Each gene has a random baseline level and amplitude, and its mean expression in a cell is the baseline scaled by how active its program is in that cell.
- Noise is added in three ways:
    - Each cell is given a random library size (how many molecules were captured)
    - Counts are drawn from a negative binomial distribution
    - Some counts are set to zero to mimic dropout, more often for lowly expressed genes. 21% of the resulting counts are zero.

**Main dataset (Paul15)** - Mouse myeloid progenitor cells from Paul et al. (2015), downloaded with `scanpy.datasets.paul15()` and saved to `data/raw/paul15.h5ad` (excluded from the repository by `.gitignore`).

- Contains 2730 cells × 3451 genes of raw counts, 75% of which are zero
- Each cell has one of the authors' 19 cluster labels: erythroid clusters 1 to 6 (Ery), 7MEP, 8Mk, 9 to 10 GMP, 11DC, 12 to 13 Baso, 14 to 15 Mo, 16 to 17 Neu, 18Eos and 19Lymph
- scanpy provides a suggested root cell (cell 840), taken from Haghverdi et al. (2016).

## Preprocessing Steps

`scripts/preprocess.py` applies three steps to the prototype counts:

1. **Normalization** - Each cell's counts are divided by its total and multiplied by 10,000, so cells are compared by the proportions of their genes rather than by how many molecules were captured.
2. **Log transform** - `log(1 + x)`, so a few very highly expressed genes do not dominate distances.
3. **Principal Component Analysis (PCA)** - Cells are projected onto the top 10 principal components. These capture 29% of the variance, while the rest is mostly noise.

No cells or genes are filtered and no sampling is done for the prototype data. Paul15 has not been preprocessed yet. scanpy's loader already restricts it to the authors' informative genes, and removing contaminated cells is still to be implemented.

## Ground Truth

For the prototype data, the true maturity and branch of each cell in `data/prototype/labels.csv` are the ground truth.

For Paul15 there is no ground truth for maturity. As planned, the authors' cluster labels and known marker genes will be used only to check branch placement.

# Initial Observations

## Behavior on Simple Examples

On the 7-node validation example from `CONCEPT.MD`, the implementation processes the edges in the planned order, accepts 2–3, 2–5, 3–4, 5–6, 0–1 and 1–2, rejects 3–5 because it would form a loop, and returns a single connected tree. This is an automated test in `tests/test_algorithm.py`. The tests also check that the total tree weight matches SciPy's `minimum_spanning_tree` on 20 random point sets. On the prototype data, the tree has the intended structure.

## Observed Surprising Behavior (on prototype data)

- **Uneven cluster sizes** - With 20 cells per cluster, cluster sizes range from 3 to 39. With 5 or 10 cells per cluster, or with 20 or more PCs (principal components), some clusters contain a single cell.
- **More PCs made results slightly worse** - Branch purity was highest with 2 PCs (0.93) and decreased as more PCs were kept (0.86 with 50 PCs). The first two PCs hold most of the developmental signal (PC1 follows maturity and PC2 separates the two branches). Because the prototype was engineered to have two branches, this result may not carry over to the Paul15 dataset.

## Preliminary Performance Measurements

Effect of cells per cluster (seed 0, 10 PCs):

| Cells per cluster | Clusters | Branch purity | Maturity gap across edges (random pairs) | A–B edges |
| --- | --- | --- | --- | --- |
| 5 | 100 | 0.94 | 0.089 (0.295) | 6 |
| 10 | 50 | 0.91 | 0.087 (0.305) | 3 |
| 20 | 25 | 0.89 | 0.089 (0.308) | 1 |
| 40 | 12 | 0.84 | 0.105 (0.307) | 0 |
| 80 | 6 | 0.88 | 0.194 (0.346) | 0 | 

# Reflection on Changes and Challenges

## Where Implementation Changed from the Original Plan

- k-means as the clustering method
- PCA and its number-of-components setting added to preprocessing
- CSV files for the prototype data

The `CONCEPT.md` pseudocode was followed closely.

## Key Challenges Faced

- **Choosing a clustering method** - I considered clustering based on a distance threshold or on cell density. I chose k-means with a fixed average cluster size for two reasons. First, the clusters need to be many small, evenly spread points along a continuous path rather than distinct cell types. Second, an average cluster size means the same thing on datasets of different sizes, while a distance threshold depends on the number of genes and the preprocessing.
- **Project setup** - Running the scripts as uv commands required adding a build backend to `pyproject.toml`. While this took some friction to set up, it should make the repository very easily accessible for anyone new to run, as just running `uv sync` should set up the environment and dependencies.

## Decisions to Manage Project Size

- **Small prototype** - 500 cells and 100 genes are enough to show the trunk-and-branch structure and are fast to generate, inspect and rerun.
- **Form a tree over clusters of cells** - As planned, Kruskal's algorithm runs on 25 clusters instead of 500 cells, which keeps the tree readable and averages out noise from individual cells. It also vastly reduces the amount of processing power required.
- **Library use for preprocessing** - k-means and PCA come from scikit-learn. Kruskal's algorithm and union-find, the focus of the project, are written by hand and tested.

# Next Steps

1. **`src/tree.py`** - root the tree at the cluster containing the root cell, find each cluster's parent and depth, list every path from the root to an end point (one per lineage), and flag unusually long edges as low-confidence connections.
2. **`src/predictions.py`** - give each cell a predicted maturity between 0 and 1 (for example, from its cluster's distance from the root along the tree) and a predicted branch.
3. **Define the scores** - decide how maturity accuracy and branch accuracy are calculated, so they can be compared with the targeted success criteria.
4. **`scripts/run_benchmarks.py`** - score the prototype results over a range of cells per cluster, number of PCs and seeds and report every combination.
5. **Paul15** - extend `preprocess.py` to read `data/raw/paul15.h5ad`, remove contaminated cells, run the pipeline with the given root cell, and check whether at least 80% of the red-cell and white-cell clusters fall on different branches.

# Generative AI Disclosure

I used Claude (Claude Code, Opus 5.5) during this stage of the project. Specifically, I used it to:

1. Set up the project's dependencies and commands in `pyproject.toml`.
2. Write all automated tests in `tests/test_algorithm.py`, including the 7-node validation example.
3. Contribute significantly to the writing of this document, including identifying the differences between my code implementation and the `CONCEPT.md` and `PROPOSAL.md` plans. Claude Code was used to extract the preliminary result observations and form a table with the values. It was also used throughout the document for formatting and general wording fixes.
4. Write sanity check print statements and plot the results tree in `main.py`.
5. Write method descriptions in `algorithm.py` and `preprocess.py`.
6. Consulted about how to design, add noise, and write output in the prototype dataset (`get_data.py`).