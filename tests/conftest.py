import os

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from phd_ms.core import ClusterGraph

DATA = os.path.join(os.path.dirname(__file__), 'data')


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


@pytest.fixture(scope='session')
def reference():
    return dict(np.load(os.path.join(DATA, 'v1_reference.npz')))


@pytest.fixture
def adata(reference):
    """AnnData with six clusterings r0 (coarse) .. r5 (fine) and spatial coordinates."""
    import anndata as ad
    labels = reference['labels']
    a = ad.AnnData(np.zeros((labels.shape[1], 1), dtype=np.float32))
    a.obsm['spatial'] = reference['spatial'].copy()
    for i, lab in enumerate(labels):
        k = lab.max() + 1
        a.obs[f'r{i}'] = pd.Categorical([str(x) for x in lab], categories=[str(x) for x in range(k)])
    a.obs['truth'] = a.obs['r1'].copy()
    return a


@pytest.fixture
def keys():
    return [f'r{i}' for i in range(6)]


def random_graph(seed, n_spots=60, n_nodes=25, n_edges=50, connected=True):
    """A ClusterGraph with random membership and distinct random edge weights in (0, 1)."""
    rng = np.random.default_rng(seed)
    pairs = set()
    if connected:  # random spanning tree
        for v in range(1, n_nodes):
            pairs.add((int(rng.integers(v)), v))
    while len(pairs) < n_edges:
        a, b = sorted(rng.choice(n_nodes, 2, replace=False).tolist())
        pairs.add((a, b))
    u, v = np.array(sorted(pairs)).T
    w = rng.permutation(np.linspace(0.01, 0.99, len(u)))
    m = rng.random((n_spots, n_nodes)) < 0.15
    m[np.arange(n_spots), rng.integers(n_nodes, size=n_spots)] = True  # every spot covered
    return ClusterGraph(sparse.csr_matrix(m.astype(np.int8)), np.zeros(n_nodes, int),
                        np.arange(n_nodes).astype(object), ['0'], np.zeros(n_nodes), u, v, w)
