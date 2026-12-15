import numpy as np
from sklearn.cluster import KMeans

# Calculate number of clusters for a given average cluster size
def n_clusters_for(n_cells, cells_per_cluster):
    if cells_per_cluster < 1:
        raise ValueError(f"cells_per_cluster must be at least 1, got {cells_per_cluster}")
    return min(n_cells, max(1, round(n_cells / cells_per_cluster)))

# Group cells into clusters with k-means
def cluster_cells(X, cells_per_cluster, seed=0):
    X = _check_matrix(X)
    k = n_clusters_for(X.shape[0], cells_per_cluster)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = kmeans.fit_predict(X)
    return labels, k

# Mean positions of the cells in each cluster
def cluster_centers(X, labels, k):
    X = _check_matrix(X)
    labels = np.asarray(labels)
    if labels.shape != (X.shape[0],):
        raise ValueError("labels must have one entry per row of X")

    counts = np.bincount(labels, minlength=k)
    if len(counts) > k or np.any(counts == 0):
        raise ValueError("every cluster 0..k-1 must contain at least one cell")

    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    return sums / counts[:, None]

# Build pairwise edges between cluster centers, weighted by distance
def build_edges(centers):
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2:
        raise ValueError("centers must be a 2D array (clusters x features)")

    diffs = centers[:, None, :] - centers[None, :, :]
    distances = np.sqrt((diffs ** 2).sum(axis=-1))

    us, vs = np.triu_indices(len(centers), k=1)
    edges = []
    for u, v in zip(us, vs):
        if np.isfinite(distances[u, v]):
            edges.append((float(distances[u, v]), int(u), int(v)))
    return edges

# Cluster the cells and build the distance graph between clusters
def build_graph(X, cells_per_cluster, seed=0):
    labels, k = cluster_cells(X, cells_per_cluster, seed)
    centers = cluster_centers(X, labels, k)
    edges = build_edges(centers)
    return labels, centers, edges

# Helper method to check matrix shape and values
def _check_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a 2D array with at least one cell (row)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    return X
