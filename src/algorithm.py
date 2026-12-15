import math


def find(parent, x):
    """Return the representative (root) of the set that contains x.

    Uses path halving: each node visited is pointed at its grandparent, which
    keeps the trees in the union-find structure shallow so later calls are fast.
    """
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(parent, size, a, b):
    """Merge the sets whose roots are a and b (union by size).

    The smaller set is attached under the larger one, so the trees stay
    shallow. Returns the root of the merged set.
    """
    if size[a] < size[b]:
        a, b = b, a
    parent[b] = a
    size[a] += size[b]
    return a

def kruskal(k, edges):
    """Build a minimum spanning tree over nodes 0..k-1.

    Edges are processed in ascending order of (w, u, v): lightest first, with
    ties broken by node index so the result is the same on every run. An edge
    is skipped if both of its nodes are already in the same set, since adding
    it would form a loop.

    Parameters:
    k : int
        Number of nodes.
    edges : iterable of (w, u, v)
        Weighted edges. Weights must be finite numbers and u, v must be
        node indices in 0..k-1.

    Returns
    -------
    mst_edges : list of (w, u, v)
        Edges in the tree, in the order they were accepted. A connected
        graph gives k-1 edges.
    n_components : int
        Number of separate pieces left. 1 means the tree spans every node;
        more than 1 means the edges could not connect all nodes, and the
        result is a forest (one tree per piece).

    Time is O(E log E) for E edges, dominated by the sort. With an edge
    between every pair of k clusters, E = k(k-1)/2, so this is O(k^2 log k).
    """
    # Check that the number of nodes makes sense
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    # Copy the edges into a list and check each one has valid nodes and a finite weight
    edges = list(edges)
    for w, u, v in edges:
        if not (0 <= u < k and 0 <= v < k):
            raise ValueError(f"edge ({w}, {u}, {v}) has a node outside 0..{k - 1}")
        if not math.isfinite(w):
            raise ValueError(f"edge ({w}, {u}, {v}) has a non-finite weight")

    # Start with every node in its own set (each node is its own root, with size 1)
    parent = list(range(k))
    size = [1] * k
    mst_edges = []
    n_components = k

    # Go through the edges from lightest to heaviest
    for w, u, v in sorted(edges):
        # Stop early: n_components == 1 means everything is already connected so the remaining edges would all form loops
        if n_components <= 1:
            break
        # Find which set each end of the edge belongs to
        a = find(parent, u)
        b = find(parent, v)
        # Keep the edge only if it joins two different sets
        if a != b:
            # Merge the two sets and record the edge
            union(parent, size, a, b)
            mst_edges.append((w, u, v))
            n_components -= 1

    return mst_edges, n_components
