import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy import sparse

from phd_ms.core import compute_domains, spot_entry_times
from conftest import random_graph


def brute_force_coreness(g, max_value=1.0):
    """Coreness straight from the definition, by sweeping thresholds.

    For root r with death d, the domain at threshold t < d is r's connected
    component in the graph of edges with weight <= t. A spot enters at the
    first threshold where one of its clusters is in that component.
    (Valid for distinct edge weights and zero births.)
    """
    tree = g.merge_tree(final_value=max_value)
    death = np.where(np.isinf(tree.death), max_value, tree.death)
    thresholds = np.concatenate([[0.0], np.sort(g.edge_weight)])
    comps = []
    for t in thresholds:
        keep = g.edge_weight <= t
        adj = sparse.coo_matrix((np.ones(keep.sum()), (g.edge_u[keep], g.edge_v[keep])),
                                shape=(g.n_nodes, g.n_nodes))
        comps.append(connected_components(adj, directed=False)[1])
    M = g.membership.toarray().astype(bool)
    out = np.zeros((g.n_spots, g.n_nodes))
    for r in range(g.n_nodes):
        entry = np.full(g.n_spots, np.inf)
        for t, lab in zip(thresholds, comps):
            if t >= death[r]:
                break
            in_domain = M[:, lab == lab[r]].any(axis=1)
            entry[in_domain & np.isinf(entry)] = t
        if death[r] > 0:
            c = (death[r] - entry) / death[r]
        else:
            c = (entry <= 0).astype(float)
        c[np.isinf(entry)] = 0
        out[:, r] = c
    return out


@pytest.mark.parametrize('seed', range(8))
def test_coreness_matches_definition(seed):
    g = random_graph(seed, connected=seed % 2 == 0)
    res = compute_domains(g)
    expected = brute_force_coreness(g)
    np.testing.assert_allclose(res.coreness, expected[:, res.roots], atol=1e-12)


def test_coreness_range_and_founding_cluster(adata, keys):
    from phd_ms.tl import cluster_graph
    g = cluster_graph(adata, keys)
    res = compute_domains(g)
    assert res.coreness.min() >= 0 and res.coreness.max() <= 1
    for j, r in enumerate(res.roots):
        assert np.all(res.coreness[g.members(r), j] == 1)


def test_selection_and_ordering(adata, keys):
    from phd_ms.tl import cluster_graph
    g = cluster_graph(adata, keys)
    full = compute_domains(g)
    assert full.n_domains == g.n_nodes
    assert np.all(np.diff(full.persistence) <= 0)
    assert full.death[0] == 1.0  # essential domain capped at max_value

    top = compute_domains(g, num_domains=5)
    np.testing.assert_array_equal(top.roots, full.roots[:5])
    np.testing.assert_array_equal(top.coreness, full.coreness[:, :5])

    filt = compute_domains(g, min_persistence=0.3)
    assert np.all(filt.persistence >= 0.3)
    # Coreness of a domain does not depend on which other domains are kept.
    np.testing.assert_array_equal(filt.coreness, full.coreness[:, :filt.n_domains])

    by_size = compute_domains(g, order='size', num_domains=4)
    norms = np.linalg.norm(full.coreness, axis=0)
    np.testing.assert_array_equal(by_size.roots, full.roots[np.argsort(-norms, kind='stable')[:4]])

    with pytest.raises(ValueError):
        compute_domains(g, order='random')


def test_spot_entry_chunking(adata, keys):
    from phd_ms.tl import cluster_graph
    g = cluster_graph(adata, keys)
    tree = g.merge_tree()
    roots = np.arange(g.n_nodes)
    np.testing.assert_array_equal(spot_entry_times(g, tree, roots),
                                  spot_entry_times(g, tree, roots, chunk_elements=1))


def test_heterogeneity(adata, keys):
    from phd_ms.tl import cluster_graph
    res = compute_domains(cluster_graph(adata, keys), num_domains=6)
    np.testing.assert_allclose(res.heterogeneity(), res.coreness @ res.persistence)
