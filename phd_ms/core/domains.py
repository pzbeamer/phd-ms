"""Multiscale domains and per-spot coreness scores.

Every node ``r`` of the cluster graph roots a component of the merge tree that
lives from ``birth[r]`` to ``death[r]``; that component is a multiscale domain.
A spot ``s`` *enters* the domain at

    e_r(s) = min over clusters v containing s of entry_r(v),

the first threshold at which some cluster containing ``s`` has joined ``r``'s
component (see :meth:`MergeTree.entry_times`). Its coreness is the fraction of
the domain's lifetime during which it belongs to the domain:

    coreness_r(s) = (death[r] - e_r(s)) / (death[r] - birth[r])   (0 if s never enters).

So spots in the founding cluster have coreness 1, spots that join just before
the domain merges away have coreness near 0.
"""
from dataclasses import dataclass

import numpy as np

ORDERS = ('persistence', 'size', 'size-persistence')


@dataclass
class MultiscaleDomains:
    """Selected multiscale domains.

    Attributes
    ----------
    coreness : np.ndarray, shape (n_spots, n_domains)
    roots : np.ndarray of int, shape (n_domains,)
        Node of the cluster graph that founds each domain.
    birth, death : np.ndarray, shape (n_domains,)
        Death is capped at ``max_value`` for the essential domain.
    graph : ClusterGraph
    tree : MergeTree
    """
    coreness: np.ndarray
    roots: np.ndarray
    birth: np.ndarray
    death: np.ndarray
    graph: object = None
    tree: object = None

    @property
    def persistence(self):
        return self.death - self.birth

    @property
    def n_domains(self):
        return len(self.roots)

    def heterogeneity(self):
        """Persistence-weighted sum of coreness at each spot."""
        return self.coreness @ self.persistence

    def __len__(self):
        return self.n_domains


def spot_entry_times(graph, tree, roots, chunk_elements=2 ** 24):
    """Entry time of every spot into each root's domain (``inf`` if never).

    Returns
    -------
    np.ndarray, shape (n_spots, len(roots))
    """
    roots = np.asarray(roots, dtype=int)
    M = graph.membership.tocsr()
    M.sort_indices()
    counts = np.diff(M.indptr)
    nonempty = np.flatnonzero(counts > 0)
    starts = M.indptr[nonempty]
    out = np.full((graph.n_spots, len(roots)), np.inf)
    step = max(1, chunk_elements // max(1, M.nnz))
    for j0 in range(0, len(roots), step):
        node_entry = tree.entry_times(roots[j0:j0 + step])  # (n_nodes, chunk)
        vals = node_entry[M.indices]                         # (nnz, chunk)
        out[nonempty, j0:j0 + step] = np.minimum.reduceat(vals, starts, axis=0)
    return out


def coreness_from_entry(entry, birth, death):
    """Coreness from spot entry times (see module docstring)."""
    life = death - birth
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (death - entry) / life
    c = np.where(life > 0, c, (entry <= birth).astype(float))
    c[~np.isfinite(entry)] = 0.0
    return np.clip(c, 0.0, 1.0)


def compute_domains(graph, tree=None, num_domains=None, min_persistence=0.0, order='persistence',
                    max_value=1.0):
    """Select multiscale domains and compute their coreness.

    Parameters
    ----------
    graph : ClusterGraph
    tree : MergeTree, optional
        Defaults to ``graph.merge_tree(final_value=max_value)``.
    num_domains : int, optional
        Keep at most this many domains (after ordering). ``None`` or 0 keeps all.
    min_persistence : float
        Drop domains with ``death - birth`` below this.
    order : {'persistence', 'size', 'size-persistence'}
        Sort by persistence, by the norm of the coreness vector, or by their
        product (all descending; ties keep node order).
    max_value : float
        Death value assigned to the essential domain.

    Returns
    -------
    MultiscaleDomains
    """
    if order not in ORDERS:
        raise ValueError(f'order must be one of {ORDERS}, got {order!r}')
    if tree is None:
        tree = graph.merge_tree(final_value=max_value)

    death_all = np.where(np.isinf(tree.death), max_value, tree.death)
    pers_all = death_all - tree.birth
    nodes = np.flatnonzero(pers_all >= min_persistence)
    # Stable sort by decreasing persistence.
    nodes = nodes[np.argsort(-pers_all[nodes], kind='stable')]

    if order == 'persistence' and num_domains:
        nodes = nodes[:num_domains]

    birth, death = tree.birth[nodes], death_all[nodes]
    coreness = coreness_from_entry(spot_entry_times(graph, tree, nodes), birth, death)

    if order != 'persistence':
        key = np.linalg.norm(coreness, axis=0)
        if order == 'size-persistence':
            key = key * (death - birth)
        perm = np.argsort(-key, kind='stable')
        if num_domains:
            perm = perm[:num_domains]
        nodes, birth, death, coreness = nodes[perm], birth[perm], death[perm], coreness[:, perm]

    return MultiscaleDomains(coreness, nodes, birth, death, graph=graph, tree=tree)
