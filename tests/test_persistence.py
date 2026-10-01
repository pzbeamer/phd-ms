import numpy as np
import pytest

from phd_ms.core import merge_tree
from conftest import random_graph


def test_path_graph():
    # 0 -0.2- 1 -0.5- 2 -0.1- 3
    t = merge_tree(np.zeros(4), [0, 1, 2], [1, 2, 3], [0.2, 0.5, 0.1])
    assert t.death.tolist() == [np.inf, 0.2, 0.5, 0.1]
    assert t.killer.tolist() == [-1, 0, 0, 2]
    assert sorted(t.members[2].tolist()) == [2, 3]
    assert sorted(t.members[0].tolist()) == [0, 1, 2, 3]
    assert t.children(0).tolist() == [1, 2]


def test_ties_are_broken_by_edge_order():
    # Both edges at 0.3: (0, 2) processed first, so 2 dies alone and 1 then joins 0.
    t = merge_tree(np.zeros(3), [1, 0], [2, 2], [0.3, 0.3])
    assert t.killer.tolist() == [-1, 0, 0]
    assert t.members[2].tolist() == [2]


def test_disconnected_components_merge_at_final_value():
    t = merge_tree(np.zeros(4), [0, 2], [1, 3], [0.1, 0.2])
    assert t.death.tolist() == [np.inf, 0.1, 1.0, 0.2]
    t = merge_tree(np.zeros(4), [0, 2], [1, 3], [0.1, 0.2], final_value=None)
    assert t.essential.tolist() == [0, 2]


def test_elder_rule_uses_births():
    # Node 0 is born later than node 1, so 0 dies at the merge.
    t = merge_tree([0.4, 0.0], [0], [1], [0.1])
    assert t.death[0] == 0.4 and np.isinf(t.death[1])  # edge can't act before both nodes exist


def test_entry_times():
    t = merge_tree(np.zeros(4), [0, 1, 2], [1, 2, 3], [0.2, 0.5, 0.1])
    e = t.entry_times([0, 2])
    assert e[:, 0].tolist() == [0.0, 0.2, 0.5, 0.5]
    assert e[:, 1].tolist() == [np.inf, np.inf, 0.0, 0.1]


@pytest.mark.parametrize('seed', range(5))
def test_matches_gudhi(seed):
    gd = pytest.importorskip('gudhi')
    g = random_graph(seed, connected=False, n_edges=20)
    t = g.merge_tree(final_value=None)
    st = g.to_simplex_tree()
    st.compute_persistence(persistence_dim_max=True)
    pairs = st.persistence_intervals_in_dimension(0)
    finite = sorted(d for d in pairs[:, 1] if np.isfinite(d) and d > 0)
    assert finite == sorted(d for d in t.death if np.isfinite(d) and d > 0)
    assert np.sum(np.isinf(pairs[:, 1])) == len(t.essential)
