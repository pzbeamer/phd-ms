import numpy as np
import pytest

import phd_ms


def test_legacy_pipeline_matches_new(adata, keys):
    pytest.importorskip('gudhi')
    with pytest.warns(DeprecationWarning, match='cluster_filtration'):
        st, clusters = phd_ms.tl.cluster_filtration(adata, keys, index='jaccard')
    assert st.num_vertices() == len(clusters)
    with pytest.warns(DeprecationWarning, match='map_multiscale'):
        old = phd_ms.tl.map_multiscale(adata.obsm['spatial'], st, clusters, num_domains=5, plots='off')
    new = phd_ms.tl.multiscale(adata, keys, index='jaccard', num_domains=5)
    np.testing.assert_array_equal(old, new.coreness)

    with pytest.warns(DeprecationWarning):
        phd_ms.tl.map_multiscale(adata.obsm['spatial'], st, clusters, filt=0.3, plots='on')
    with pytest.warns(DeprecationWarning):
        labels = phd_ms.tl.construct_clustering(adata, [0, 1, 2], None, plots=True)
    assert len(labels) == adata.n_obs
    with pytest.warns(DeprecationWarning):
        phd_ms.tl.plot_multiscale(new.coreness[:, 0], adata.obsm['spatial'])
    with pytest.warns(DeprecationWarning):
        phd_ms.tl.plot_singlescale(adata, keys[:1], adata.obsm['spatial'])


def test_legacy_benchmark(adata, keys):
    pytest.importorskip('ot')
    res = phd_ms.tl.multiscale(adata, keys)
    np.random.seed(0)
    with pytest.warns(DeprecationWarning):
        out = phd_ms.tl.ground_truth_benchmark(adata.obs['truth'], res.coreness, adata.obsm['spatial'],
                                               nmi_iterations=100)
    assert 'nmi' in out and 'wasserstein costs' in out


def test_legacy_point_click(adata, keys, monkeypatch):
    pytest.importorskip('gudhi')
    import sys, types, builtins
    clicks = iter([[], [tuple(adata.obsm['spatial'][0])]])

    class FakeClicker:
        def __init__(self, *a, **k):
            self.p = next(clicks)

        def get_positions(self):
            return {'spot': self.p}

    monkeypatch.setitem(sys.modules, 'mpl_point_clicker', types.SimpleNamespace(clicker=FakeClicker))
    answers = iter(['', 'E'])
    monkeypatch.setattr(builtins, 'input', lambda prompt='': next(answers))
    with pytest.warns(DeprecationWarning):
        st, clusters = phd_ms.tl.cluster_filtration(adata, keys)
    with pytest.warns(DeprecationWarning):
        shown = phd_ms.tl.point_click_multiscale(adata.obsm['spatial'], st, clusters)
    assert len(shown) >= 1 and all(v[0] > 0.95 for v in shown)
