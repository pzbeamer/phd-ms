"""Pin v2 against phd_ms v1.3 outputs (see data/make_reference.py)."""
import numpy as np
import pytest

from phd_ms.tl import cluster_graph


@pytest.mark.parametrize('index', ['containment', 'jaccard'])
def test_graph_and_diagram_match_v1(adata, keys, reference, index):
    g = cluster_graph(adata, keys, index=index)
    np.testing.assert_array_equal(np.array(sorted(g.edges())), reference[f'{index}_edges'])
    np.testing.assert_array_equal(g.node_sizes(), reference[f'{index}_cluster_sizes'])
    t = g.merge_tree()
    np.testing.assert_array_equal(t.death, reference[f'{index}_death'])
    np.testing.assert_array_equal([len(m) for m in t.members], reference[f'{index}_component_sizes'])
