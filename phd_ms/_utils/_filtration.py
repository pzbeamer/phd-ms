"""Zero-dimensional persistence on the cluster graph.

The cluster graph has one vertex per cluster (across all resolutions) and an
edge between overlapping clusters at neighbouring resolutions, weighted by
``1 - overlap``. We sweep a threshold over the edge weights and track
connected components with a union-find structure, applying the elder rule:
when two components merge, the one with the later birth dies (ties broken by
the smaller vertex index surviving).

Besides the persistence diagram, we record the members of each component at
the moment it dies. These "component member lists" (historically called
``cocycles``) define the multiscale domains.
"""
import numpy as np


def simplex_tree_to_graph(simplex_tree):
    """Extract vertex values and weighted edges from a gudhi SimplexTree.

    Returns
    -------
    vertex_values : np.ndarray, shape (n_vertices,)
        Filtration value of each vertex (index = vertex id).
    edges : list of (float, int, int)
        ``(weight, u, v)`` with ``u < v``, for every 1-simplex.
    """
    n = simplex_tree.num_vertices()
    vertex_values = np.zeros(n)
    edges = []
    for simplex, value in simplex_tree.get_skeleton(1):
        if len(simplex) == 1:
            vertex_values[simplex[0]] = value
        else:
            u, v = sorted(simplex)
            edges.append((value, u, v))
    return vertex_values, edges


def union_find_persistence(vertex_values, edges, final_value=1.0):
    """0-dimensional persistence of a weighted graph, with component membership.

    Parameters
    ----------
    vertex_values : array-like, shape (n,)
        Birth value of each vertex.
    edges : iterable of (weight, u, v)
        Weighted edges. Processed in order of ``(weight, u, v)``, which makes
        tie-breaking between equal-weight edges deterministic.
    final_value : float
        Any components still separate after all edges are processed are merged
        into the eldest component at this value (the graph is treated as
        complete at ``final_value``). The eldest component never dies and gets
        death ``np.inf``.

    Returns
    -------
    diagram : list of [0, birth, death]
        One entry per vertex, indexed by vertex id. Each vertex is the
        representative (eldest vertex) of the component that was born with it.
    components : list of list of int
        ``components[k]`` is the list of vertices in vertex ``k``'s component
        at the moment it died (all vertices for the eldest component).
    """
    vertex_values = np.asarray(vertex_values, dtype=float)
    n = len(vertex_values)
    # Elder rule key: earlier birth wins, then smaller index.
    elder_key = list(zip(vertex_values, range(n)))

    parent = list(range(n))
    members = [[k] for k in range(n)]
    death = [np.inf] * n

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    def union(u, v, value):
        ru, rv = find(u), find(v)
        if ru == rv:
            return
        survivor, killed = (ru, rv) if elder_key[ru] < elder_key[rv] else (rv, ru)
        parent[killed] = survivor
        death[killed] = value
        # members[killed] is frozen from here on: it records the component at death.
        members[survivor].extend(members[killed])

    for w, u, v in sorted(edges):
        union(u, v, w)

    roots = sorted({find(k) for k in range(n)}, key=lambda r: elder_key[r])
    for r in roots[1:]:
        union(roots[0], r, final_value)

    diagram = [[0, vertex_values[k], death[k]] for k in range(n)]
    return diagram, members


def get_sub_features(components, diagram, feature, feature_list=None):
    """Greedily decompose ``feature`` into the components that merged into it.

    Scans ``components`` in order and repeatedly takes the first one that is a
    strict subset of what remains of ``feature``, recording it together with
    its death value. ``components`` and ``diagram`` should be aligned and sorted
    by decreasing death.

    Parameters
    ----------
    components : sequence of iterables of int
    diagram : sequence of [dim, birth, death], aligned with ``components``
    feature : set of int
        The set of vertices to decompose.
    feature_list : list, optional
        List to append ``(subset, death)`` pairs to (returned).
    """
    if feature_list is None:
        feature_list = []
    component_sets = [set(c) for c in components]
    remaining = set(feature)
    while True:
        j = next((j for j, c in enumerate(component_sets) if c < remaining), None)
        if j is None:
            return feature_list
        feature_list.append((component_sets[j], diagram[j][2]))
        remaining -= component_sets[j]
