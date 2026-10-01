"""The cluster graph: clusters from several clusterings, linked by overlap."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

INDICES = ('containment', 'jaccard')


def as_categorical(labels):
    """Coerce labels to a pandas Categorical with a sensible category order.

    Existing categoricals keep their category order. Otherwise categories are
    sorted, numerically if every label looks like an integer (so that '10'
    comes after '9'). Missing values (NaN/None) stay missing.
    """
    if isinstance(labels, pd.Series):
        labels = labels.array
    if isinstance(labels, pd.Categorical):
        return labels
    labels = pd.Categorical(np.asarray(labels, dtype=object))
    cats = list(labels.categories)
    try:
        cats = sorted(cats, key=lambda c: int(c))
    except (TypeError, ValueError):
        pass
    return labels.reorder_categories(cats)


@dataclass
class ClusterGraph:
    """Clusters (nodes) from several clusterings ("layers") and their overlaps (edges).

    Attributes
    ----------
    membership : scipy.sparse.csr_matrix, shape (n_spots, n_nodes)
        ``membership[s, v]`` is 1 if spot ``s`` belongs to cluster ``v``.
    node_layer : np.ndarray of int, shape (n_nodes,)
        Layer (clustering) each node comes from; -1 if unknown.
    node_label : np.ndarray of object, shape (n_nodes,)
        Original label of each cluster within its clustering.
    layer_names : list of str
    birth : np.ndarray of float, shape (n_nodes,)
        Filtration value at which each node appears (0 for ordinary clusterings).
    edge_u, edge_v : np.ndarray of int, shape (n_edges,)
        Edge endpoints, with ``edge_u < edge_v``.
    edge_weight : np.ndarray of float, shape (n_edges,)
        ``1 - overlap`` between the two clusters.
    """
    membership: sparse.csr_matrix
    node_layer: np.ndarray
    node_label: np.ndarray
    layer_names: list
    birth: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_weight: np.ndarray
    index: str = 'containment'
    meta: dict = field(default_factory=dict)

    @property
    def n_spots(self):
        return self.membership.shape[0]

    @property
    def n_nodes(self):
        return self.membership.shape[1]

    @property
    def n_edges(self):
        return len(self.edge_weight)

    def members(self, node):
        """Spot indices of cluster ``node``."""
        col = self.membership.getcol(node)
        return np.sort(col.nonzero()[0])

    def node_sizes(self):
        return np.asarray(self.membership.sum(axis=0)).ravel()

    def edges(self):
        """Edges as a list of ``(weight, u, v)`` tuples."""
        return list(zip(self.edge_weight.tolist(), self.edge_u.tolist(), self.edge_v.tolist()))

    # ------------------------------------------------------------------ builders

    @classmethod
    def from_labelings(cls, labelings, layer_names=None, index='containment', pairs=None, birth=None):
        """Build the cluster graph from a list of clusterings.

        Parameters
        ----------
        labelings : list of array-like, each of length n_spots
            Cluster labels per spot (NaN = unlabelled). Order matters: nodes are
            numbered layer by layer, and with the elder rule earlier nodes
            survive ties, so list the *finest* clustering first.
        layer_names : list of str, optional
        index : {'containment', 'jaccard'}
            Edge weight between cluster A (from the first layer of a pair) and
            B: ``1 - |A & B| / |A|`` or ``1 - |A & B| / |A | B|``.
        pairs : list of (int, int), optional
            Which layers to connect. Defaults to consecutive layers
            ``[(0, 1), (1, 2), ...]``.
        birth : array-like, optional
            Birth value of each node (defaults to 0).
        """
        if index not in INDICES:
            raise ValueError(f"index must be one of {INDICES}, got {index!r}")
        cats = [as_categorical(lab) for lab in labelings]
        n_spots = len(cats[0])
        if any(len(c) != n_spots for c in cats):
            raise ValueError('All labelings must have the same length')
        if layer_names is None:
            layer_names = [str(i) for i in range(len(cats))]
        if pairs is None:
            pairs = [(i, i + 1) for i in range(len(cats) - 1)]

        codes = [np.asarray(c.codes) for c in cats]
        sizes = [len(c.categories) for c in cats]
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        n_nodes = int(offsets[-1])

        rows, cols = [], []
        for layer, c in enumerate(codes):
            ok = c >= 0
            rows.append(np.flatnonzero(ok))
            cols.append(c[ok] + offsets[layer])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        membership = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                                       shape=(n_spots, n_nodes))

        node_layer = np.repeat(np.arange(len(cats)), sizes)
        node_label = np.array([lab for c in cats for lab in c.categories], dtype=object)

        eu, ev, ew = [], [], []
        for a, b in pairs:
            u, v, w = _overlap_edges(codes[a], codes[b], sizes[a], sizes[b], index)
            eu.append(u + offsets[a])
            ev.append(v + offsets[b])
            ew.append(w)
        eu = np.concatenate(eu) if eu else np.zeros(0, int)
        ev = np.concatenate(ev) if ev else np.zeros(0, int)
        ew = np.concatenate(ew) if ew else np.zeros(0)
        lo, hi = np.minimum(eu, ev), np.maximum(eu, ev)

        birth = np.zeros(n_nodes) if birth is None else np.asarray(birth, dtype=float)
        return cls(membership, node_layer, node_label, list(layer_names), birth,
                   lo.astype(int), hi.astype(int), ew.astype(float), index=index)

    @classmethod
    def from_simplex_tree(cls, simplex_tree, clusters, n_spots=None):
        """Build from a gudhi SimplexTree and a list of spot-index sets (legacy format)."""
        n_nodes = simplex_tree.num_vertices()
        if n_spots is None:
            n_spots = 1 + max((max(c) for c in clusters if len(c)), default=-1)
        rows = np.concatenate([np.fromiter(c, dtype=int, count=len(c)) for c in clusters])
        cols = np.repeat(np.arange(len(clusters)), [len(c) for c in clusters])
        membership = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                                       shape=(n_spots, n_nodes))
        birth = np.zeros(n_nodes)
        eu, ev, ew = [], [], []
        for simplex, value in simplex_tree.get_skeleton(1):
            if len(simplex) == 1:
                birth[simplex[0]] = value
            else:
                a, b = sorted(simplex)
                eu.append(a), ev.append(b), ew.append(value)
        return cls(membership, np.full(n_nodes, -1), np.arange(n_nodes).astype(object), [], birth,
                   np.array(eu, dtype=int), np.array(ev, dtype=int), np.array(ew, dtype=float),
                   index='unknown')

    # ------------------------------------------------------------------ exports

    def to_simplex_tree(self):
        """Export as a gudhi SimplexTree (requires ``gudhi``)."""
        try:
            import gudhi as gd
        except ImportError as e:
            raise ImportError('to_simplex_tree requires gudhi: pip install gudhi') from e
        st = gd.SimplexTree()
        for v in range(self.n_nodes):
            st.insert([v], float(self.birth[v]))
        for w, u, v in self.edges():
            st.insert([u, v], w)
        return st

    def clusters(self):
        """List of sets of spot indices, one per node (legacy format)."""
        csc = self.membership.tocsc()
        return [set(csc.indices[csc.indptr[v]:csc.indptr[v + 1]].tolist()) for v in range(self.n_nodes)]

    def merge_tree(self, final_value=1.0):
        """0-dimensional persistence of this graph; see :func:`phd_ms.core.merge_tree`."""
        from .persistence import merge_tree
        return merge_tree(self.birth, self.edge_u, self.edge_v, self.edge_weight, final_value=final_value)


def _overlap_edges(a, b, n_a, n_b, index):
    """Edges between clusters of labelings ``a`` and ``b`` (integer codes, -1 = missing)."""
    both = (a >= 0) & (b >= 0)
    counts = np.zeros((n_a, n_b), dtype=np.int64)
    np.add.at(counts, (a[both], b[both]), 1)
    size_a = np.bincount(a[a >= 0], minlength=n_a)
    size_b = np.bincount(b[b >= 0], minlength=n_b)
    u, v = np.nonzero(counts)
    inter = counts[u, v]
    if index == 'containment':
        w = 1 - inter / size_a[u]
    else:
        w = 1 - inter / (size_a[u] + size_b[v] - inter)
    return u, v, w
