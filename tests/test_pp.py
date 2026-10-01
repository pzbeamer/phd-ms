import numpy as np
import pytest

import phd_ms


@pytest.fixture
def small(adata):
    rng = np.random.default_rng(0)
    adata.obsm['X_emb'] = np.c_[adata.obsm['spatial'], rng.normal(size=(adata.n_obs, 3))]
    return adata


def test_leiden(small):
    pytest.importorskip('leidenalg')
    keys = phd_ms.pp.leiden(small, resolutions=[0.8, 0.2], use_rep='X_emb', n_neighbors=10)
    assert keys == ['leiden_0.200', 'leiden_0.800']  # sorted by resolution, coarse first
    assert len(small.obs['leiden_0.800'].cat.categories) >= len(small.obs['leiden_0.200'].cat.categories)
    phd_ms.tl.multiscale(small, keys)


def test_leiden_errors(small):
    with pytest.raises(ValueError):
        phd_ms.pp.leiden(small, resolutions=[0.1, 0.2], res_keys=['a'], use_rep='X_emb')
    with pytest.raises(ValueError):
        phd_ms.pp.leiden(small, resolutions=[0.1], use_rep='X_emb', flavor='louvain')


def test_reflect(small):
    before = small.obsm['spatial'].copy()
    phd_ms.pp.reflect(small, axes=['y'])
    np.testing.assert_array_equal(small.obsm['spatial'][:, 1], -before[:, 1])
    with pytest.raises(ValueError):
        phd_ms.pp.reflect(small, axes=['z'])
