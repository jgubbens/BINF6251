# Project Snapshot

## Recap of Project

### Research Question
Can Kruskal's algorithm predict the order in which cells matrue using only gene expression profiles?

### Algorithm
I will use Kruskal's algorithm, a graph algorithm used to build a minimum spanning tree (MST). Cells will be grouped into clusters with similar attributes. Each cluster will be treated as a node in the tree, while edge weights will represent the distance between clusters. The root of the tree will mark the beginning of development, with paths from the root downward representing cell lineage.

### Data
For my prototype dataset, I will simulate single-cell counts in which one cell population splits into two as it matures. Since data will synthetic, each cell will have true maturity and branch labels.

For my main dataset, I will use mouse blood cell progenitors, loaded with ```scanpy.datasets.paul15()```. This dataset contains gene expression data for over 2000 cells, but has no ground truth maturity labels.

# What is implemented

In progress

# Prototype Demo Description

# Data Documentation

# Initial Observations

# Reflection on Changes and Challenges

# Next Steps