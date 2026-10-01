import numpy as np
import pandas as pd
import pytest

from phd_ms.core import ClusterGraph, as_categorical


def naive_edges(labelings, index):
    """Reference implementation with Python sets (fine layer first)."""
    clusters, offset, edges = [], 0, []
    layers = []
    for lab in labelings:
        cats = sorted(set(lab))
        layers.append([(offset + i, {s for s, x in enumerate(lab) if x == c}) for i, c in enumerate(cats)])
        offset += len(cats)
    for fine, coarse in zip(layers, layers[1:]):
        for u, f in fine:
            for v, c in coarse:
                if f & c:
                    w = 1 - len(f & c) / (len(f) if index == 'containment' else len(f | c))
                    edges.append((w, u, v))
    return sorted(edges)


@pytest.mark.parametrize('index', ['containment', 'jaccard'])
def test_edges_match_set_implementation(reference, index):
    labs = [list(l) for l in reference['labels'][::-1]]  # fine first
    g = ClusterGraph.from_labelings(labs, index=index)
    assert sorted(g.edges()) == naive_edges(labs, index)


def test_numbering_and_membership():
    fine, coarse = [0, 0, 1, 1, 2], [0, 0, 0, 1, 1]
    g = ClusterGraph.from_labelings([fine, coarse], layer_names=['fine', 'coarse'])
    assert g.n_nodes == 5 and g.n_spots == 5
    assert list(g.node_layer) == [0, 0, 0, 1, 1]
    assert list(g.members(3)) == [0, 1, 2]
    assert g.clusters()[1] == {2, 3}
    assert np.array_equal(g.node_sizes(), [2, 2, 1, 3, 2])


def test_missing_labels_are_ignored():
    fine = pd.Series(pd.Categorical(['a', 'a', None, 'b']))
    coarse = pd.Series(pd.Categorical(['x', 'x', 'x', 'x']))
    g = ClusterGraph.from_labelings([fine, coarse])
    assert g.membership[2].nnz == 1  # only in the coarse cluster
    assert sorted(g.edges()) == [(0.0, 0, 2), (0.0, 1, 2)]


def test_integer_like_labels_sort_numerically():
    cat = as_categorical(['10', '9', '2'])
    assert list(cat.categories) == ['2', '9', '10']
    cat = pd.Categorical(['b', 'a'], categories=['b', 'a'])
    assert list(as_categorical(cat).categories) == ['b', 'a']  # existing order kept


def test_custom_pairs():
    a, b, c = [0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0]
    g = ClusterGraph.from_labelings([a, b, c], pairs=[(0, 2)])
    assert sorted(g.edges()) == [(0.0, 0, 4), (0.0, 1, 4)]


def test_bad_index():
    with pytest.raises(ValueError):
        ClusterGraph.from_labelings([[0], [0]], index='dice')


def test_simplex_tree_roundtrip(reference):
    pytest.importorskip('gudhi')
    g = ClusterGraph.from_labelings(list(reference['labels'][::-1]))
    st = g.to_simplex_tree()
    assert st.num_vertices() == g.n_nodes
    g2 = ClusterGraph.from_simplex_tree(st, g.clusters(), n_spots=g.n_spots)
    assert sorted(g2.edges()) == sorted(g.edges())
    assert (g2.membership != g.membership).nnz == 0
