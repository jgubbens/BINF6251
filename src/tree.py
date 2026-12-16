from collections import deque

import numpy as np

# List the neighbors of every node in thhe tree
def adjacency(k, mst_edges):
    neighbors = [[] for i in range(k)]
    for w, u, v in mst_edges:
        if not (0 <= u < k and 0 <= v < k):
            raise ValueError(f"edge ({w}, {u}, {v}) has a node outside 0..{k - 1}")
        neighbors[u].append((v, w))
        neighbors[v].append((u, w))
    return neighbors

# Set the root node of the tree, using BFS to set network structure
def root_tree(k, mst_edges, root):
    if not 0 <= root < k:
        raise ValueError(f"root {root} is outside 0..{k - 1}")

    neighbors = adjacency(k, mst_edges)
    parent = [-1] * k
    depth = [-1] * k
    distance = [float("nan")] * k
    order = []

    # Start at the root, then visit nodes one layer at a time
    depth[root] = 0
    distance[root] = 0.0
    queue = deque([root])
    while queue:
        u = queue.popleft()
        order.append(u)
        for v, w in sorted(neighbors[u]):
            if depth[v] == -1:
                parent[v] = u
                depth[v] = depth[u] + 1
                distance[v] = distance[u] + w
                queue.append(v)

    if len(order) != k:
        missing = sorted(set(range(k)) - set(order))
        raise ValueError(f"nodes {missing} are not connected to root {root}")
    return parent, depth, distance, order

# List each node's children 
def children_of(parent):
    children = [[] for _ in parent]
    for v, u in enumerate(parent):
        if u != -1:
            children[u].append(v)
    return children

# Distance from the root to the farthest node in each node's subtree
def deepest_distance(parent, order, distance):
    deepest = list(distance)
    # Go through the nodes leaves-first, so every child is finished before its parent
    for v in reversed(order):
        u = parent[v]
        if u != -1:
            deepest[u] = max(deepest[u], deepest[v])
    return deepest

# Remove short side branches (spurs) caused by noise
# A side branch's length is the distance from the split it starts at to the farthest cluster in it.
# At each split, the longest child branch is always kept. Every other child is pruned, along with
# everything below it, if its length is below min_branch_fraction times the longest root-to-leaf distance.
# Measuring against the whole tree keeps the cutoff the same however many clusters there are.
# Returns kept = True for every node that stays in the tree
def prune_spurs(parent, order, distance, min_branch_fraction=0.2):
    if not 0 <= min_branch_fraction <= 1:
        raise ValueError(f"min_branch_fraction must be between 0 and 1, got {min_branch_fraction}")
    children = children_of(parent)
    deepest = deepest_distance(parent, order, distance)
    cutoff = min_branch_fraction * max(distance)
    kept = [True] * len(parent)

    for u in order:
        if not kept[u]:
            for c in children[u]:
                kept[c] = False
            continue
        if len(children[u]) < 2:
            continue
        # Keep the longest child branch and prune the other short ones
        longest = max(children[u], key=lambda c: (deepest[c], -c))
        for c in children[u]:
            if c != longest and deepest[c] - distance[u] < cutoff:
                kept[c] = False
    return kept

# For each node, the closest node at or above it that was kept after pruning
# Kept nodes map to themselves and pruned nodes map to where their spur joins the tree
def attach_points(parent, kept):
    attach = []
    for v in range(len(parent)):
        while not kept[v]:
            v = parent[v]
        attach.append(v)
    return attach

# List each node's children, counting only kept nodes
def kept_children(parent, kept=None):
    if kept is None:
        return children_of(parent)
    return [[c for c in kids if kept[c]] if kept[u] else [] for u, kids in enumerate(children_of(parent))]

# List every path from the root to a leaf of the tree
# If kept is given, pruned nodes are ignored
def lineage_paths(parent, root, kept=None):
    children = kept_children(parent, kept)
    leaves = [v for v in range(len(parent)) if not children[v] and (kept is None or kept[v])]

    paths = []
    for leaf in leaves:
        # Walk from the leaf back up to the root, then reverse
        path = [leaf]
        while path[-1] != root:
            path.append(parent[path[-1]])
        paths.append(path[::-1])
    return paths

# Find nodes where the tree splits - with 2 or more children
# If kept is given, pruned nodes are ignored
def branch_points(parent, kept=None):
    return [u for u, kids in enumerate(kept_children(parent, kept)) if len(kids) >= 2]

# Flag long edges as low-confidence
def long_edges(mst_edges, iqr_factor=1.5):
    if iqr_factor < 0:
        raise ValueError(f"iqr_factor must be non-negative, got {iqr_factor}")
    if not mst_edges:
        return [], float("inf")

    weights = np.array([w for w, _, _ in mst_edges], dtype=float)
    q1, q3 = np.percentile(weights, [25, 75])
    cutoff = float(q3 + iqr_factor * (q3 - q1))
    flagged = sorted((e for e in mst_edges if e[0] > cutoff), reverse=True)
    return flagged, cutoff

# Combines the functions above - roots the MST, prunes spurs and finds its lineages
# paths and branch_points describe the pruned tree, while parent, depth, distance, order and children describe the full tree
def build_tree(k, mst_edges, root, iqr_factor=1.5, min_branch_fraction=0.2):
    parent, depth, distance, order = root_tree(k, mst_edges, root)
    kept = prune_spurs(parent, order, distance, min_branch_fraction)
    flagged, cutoff = long_edges(mst_edges, iqr_factor)
    return {
        "root": root,
        "parent": parent,
        "depth": depth,
        "distance": distance,
        "order": order,
        "children": children_of(parent),
        "kept": kept,
        "attach": attach_points(parent, kept),
        "paths": lineage_paths(parent, root, kept),
        "branch_points": branch_points(parent, kept),
        "long_edges": flagged,
        "long_edge_cutoff": cutoff,
    }
