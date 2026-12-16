# What Went Right

Overall, this project was successful in applying Kruskal's algorithm to find the order in which cells mature and where cell lineages split using single-cell gene expression. The full pipeline works from start to finish, taking raw counts and producing a maturity and branch for every cell cluster. Kruskal's algorithm was hand-written and tested comprehensively with a pre-written 7-node example (detailed in CONCEPT.md). The application to the Paul15 dataset met the target accuracies, which were lowered from the originally proposed 90% to 80% after testing with prototype data. The project has 169 automated tests (written by Claude without context of the code), all of which pass.

# What Went Wrong or Was Hard

## Concrete challenges or missteps (e.g., underestimated complexity, unstable training, bad initial data).

- The original threshold of 90% accuracy was far too ambitious, which was quickly noticeable when run on the synthetic prototype dataset. With this, the target was lowered to 80%, which was met on both synthetic and real data with minimal tuning.
- The defaults were chosen before the benchmark existed to avoid testing on the same data that settings were tuned on. While good in theory, the default settings were not a strong choice.
- The step after building the tree was much harder than anticipated. Kruskal's algorithm ended up being one of the easiest parts of this project. Rooting the tree and removing the short noisy branches that were created took much more thought and effort. Without pruning, almost every cluster in Paul15 would have started its own "branch" in the minimum spanning tree.
- Results depend much more heavily on the k-means seed than expected.
- The proposal stated that contaminated cells would be detected during preprocessing. In the end I removed the 11DC and 19Lymph clusters using the authors' labels. This works, but it relies on the authors' labels rather than on anything the method finds.

## What would you do differently if you started over?

- I would build the benchmark before choosing any defaults to try to decide a stronger combination, choosing the defaults from a prototype-only sweep.
- I would make the prototype harder and a little more realistic. The prototype data has a single clean split into two equal branches, which made it favor 2 PCs and large clusters while Paul15 favored 5 to 10 PCs and 20 to 40 cells per cluster, and scored only 0.44 to 0.64 with 80 cells per cluster. A prototype with more branches, uneven branch sizes, and more genes might have been a better stand in for real data.

## What were your personal learning obstacles during this project? How did you attempt to address them, and how would you fix them if you couldn't?

My biggest personal learning obstacles for this project were with understanding of the biology, such as identifying which cells were noise that needed to be removed in the Paul15 dataset. I also struggled with the single-cell preprocessing (normalization, PCA), as that type of work was still relatively new to me. Understanding the structure of the Paul15 dataset was difficult as well, but I was able to understand it better with time.

# Algorithmic Lessons

## Insights about your chosen algorithm/class in real use.

- While Kruskal's algorithm creates deterministic results, its input is not deterministic. In practice, the nodes of the tree come from k-means, so the random seed changes the nodes, then the weights, then the tree. Most of the variation in results comes from this step.
- Small changes in distances can have big impacts on the tree's shape. If two candidate edges are close in length, even a small shift in the cluster centers can decide which one is kept, which can move where a branch attaches.

## How well does it fit the problem?

Kruskal's algorithm fits the basic picture of the problem well. Since cells change gradually and development is roughly a tree, connecting similar clusters with the least total change produces a sensible ordering. On Paul15, red-cell and white-cell types were able to be clearly separated.

The algorithm had some struggles as well, such as the fact that it will always connect everything, even when cells are completely unrelated. It also exclusively builds a minimum spanning tree, meaning lineages cannot merge again. While that isn't a problem for this particular data, it may be in other areas of biology.

## Tradeoffs between accuracy, complexity, and implementation complexity.

Cluster size is the biggest example of tradeoffs between accuracy and complexity. Using larger clusters smooths out noise and reduces the complexity and computational power required for the implementation. However, larger clusters are capable of losing some detail, which could reduce the effectiveness of the algorithm.

# Future Directions

## Ideas for extending or improving the project (algorithm variants, better data, different evaluation methods, integration into larger pipelines).

- Combining trees across seeds: It could be a good idea to build the tree for many k-means seeds keep the edges that appear in most of them while discarding the rest. This would give each edge a confidence value and make results less dependent on one seed.
- Trying other distance measurements: Euclidean distance on PCs was the only option tested in this project. Testing of correlation distance, or distances along a nearest-neighbor graph of cells, may end with better results.
- Use data with real time labels: The Paul15 dataset doesn't have real ground truth labels of matury. Finding a more temporally detailed dataset, where cells are collected at known days, could allow maturity to be scored on real cells and not only on the simulation.

# Generative AI Disclosure (If Used)

Claude Opus 5.5 was used for the following tasks:

- Writing all testing scripts in full.
- Writing the benchmarking scripts in full.
- Creation of all analytic plots.
- Write the Usage and Options section and the pipeline overview in the README.
- Fetch information from Paul15 publication and dataset, including author labeled cell clusters and root cell.
- Write documentation throughout, including code docstring comments for more complex methods.
- Write some analysis code in the Paul15 notebook, including calculating the percentage of correct splits between white and red blood cells.