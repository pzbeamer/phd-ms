"""Zero-dimensional persistence (elder rule) with the full merge history."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MergeTree:
    """Result of an elder-rule union-find sweep over a weighted graph.

    Every node ``k`` is born at ``birth[k]`` as the root of its own component.
    When two components merge, the one whose root is younger (later birth,
    then larger index) dies.

    Attributes
    ----------
    birth : np.ndarray, shape (n,)
    death : np.ndarray, shape (n,)
        Value at which node ``k``'s component died; ``inf`` if it never does.
    killer : np.ndarray of int, shape (n,)
        Root of the component that absorbed node ``k``'s component, or -1.
    members : list of np.ndarray
        Nodes in node ``k``'s component at the moment it died (all nodes in its
        connected component, for an essential class).
    """
    birth: np.ndarray
    death: np.ndarray
    killer: np.ndarray
    members: list

    @property
    def n_nodes(self):
        return len(self.birth)

    @property
    def essential(self):
        """Nodes whose component never dies."""
        return np.flatnonzero(np.isinf(self.death))

    def persistence(self, max_value=None):
        """``death - birth``, with infinite deaths replaced by ``max_value`` if given."""
        death = self.death if max_value is None else np.where(np.isinf(self.death), max_value, self.death)
        return death - self.birth

    def diagram(self):
        """Persistence diagram as an ``(n, 2)`` array of ``(birth, death)``."""
        return np.column_stack([self.birth, self.death])

    def children(self, node):
        """Nodes whose components were absorbed directly into ``node``'s component."""
        return np.flatnonzero(self.killer == node)

    def entry_times(self, roots):
        """When each node joins each root's component.

        Node ``v`` belongs to root ``r``'s component from ``entry[v, j]`` until
        ``r`` dies, where ``r = roots[j]``. It is ``birth[r]`` for ``v == r``,
        otherwise the death of the last component on ``v``'s merge path before
        reaching ``r``. Nodes that never join ``r`` get ``inf``.

        Returns
        -------
        np.ndarray, shape (n_nodes, len(roots))
        """
        roots = np.asarray(roots, dtype=int)
        col = np.full(self.n_nodes, -1)
        col[roots] = np.arange(len(roots))
        entry = np.full((self.n_nodes, len(roots)), np.inf)
        for v in range(self.n_nodes):
            if col[v] >= 0:
                entry[v, col[v]] = self.birth[v]
            cur = v
            while self.killer[cur] >= 0:
                r = self.killer[cur]
                if col[r] >= 0:
                    entry[v, col[r]] = self.death[cur]
                cur = r
        return entry


def merge_tree(birth, edge_u, edge_v, edge_weight, final_value=1.0):
    """Elder-rule union-find over a weighted graph.

    Parameters
    ----------
    birth : array-like, shape (n,)
        Birth value of each node.
    edge_u, edge_v, edge_weight : array-like, shape (m,)
        Edges, processed in order of ``(weight, u, v)`` so that ties are
        broken deterministically. An edge is only processed once both its
        endpoints are born (its effective value is the max of the three).
    final_value : float or None
        Components still separate after all edges are merged into the eldest
        one at this value, as if the graph were complete there. ``None``
        leaves them as additional essential classes.

    Returns
    -------
    MergeTree
    """
    birth = np.asarray(birth, dtype=float)
    n = len(birth)
    u = np.asarray(edge_u, dtype=int)
    v = np.asarray(edge_v, dtype=int)
    w = np.maximum(np.asarray(edge_weight, dtype=float), np.maximum(birth[u], birth[v]))
    order = np.lexsort((v, u, w))

    # Elder rule: compare (birth, index); rank[k] is k's position in that order.
    rank = np.empty(n, dtype=int)
    rank[np.lexsort((np.arange(n), birth))] = np.arange(n)

    parent = np.arange(n)
    members = [[k] for k in range(n)]
    death = np.full(n, np.inf)
    killer = np.full(n, -1)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a, b, value):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        survivor, dead = (ra, rb) if rank[ra] < rank[rb] else (rb, ra)
        parent[dead] = survivor
        death[dead] = value
        killer[dead] = survivor
        members[survivor].extend(members[dead])  # members[dead] is now frozen

    for i in order:
        union(u[i], v[i], w[i])

    if final_value is not None and n:
        roots = sorted({find(k) for k in range(n)}, key=lambda r: rank[r])
        for r in roots[1:]:
            union(roots[0], r, max(final_value, birth[r]))

    return MergeTree(birth, death, killer, [np.array(m) for m in members])
