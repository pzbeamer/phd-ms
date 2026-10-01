import numpy as np
import pytest

import phd_ms


def test_multiscale_writes_results(adata, keys):
    res = phd_ms.tl.multiscale(adata, keys, num_domains=8)
    assert adata.obsm['multiscale'].shape == (adata.n_obs, 8)
    uns = adata.uns['multiscale']
    np.testing.assert_array_equal(uns['root'], res.roots)
    assert uns['root_key'][0] == 'r5'  # essential domain is founded by a finest-level cluster
    assert uns['params']['res_keys'] == keys
    np.testing.assert_allclose(phd_ms.tl.heterogeneity(adata), res.heterogeneity())



def test_h5ad_roundtrip(adata, keys, tmp_path):
    import anndata as ad
    phd_ms.tl.multiscale(adata, keys, num_domains=3)
    adata.write_h5ad(tmp_path / 'a.h5ad')
    b = ad.read_h5ad(tmp_path / 'a.h5ad')
    np.testing.assert_array_equal(b.obsm['multiscale'], adata.obsm['multiscale'])


def test_keys_not_mutated(adata, keys):
    before = list(keys)
    phd_ms.tl.cluster_graph(adata, keys)
    assert keys == before


def test_assign_domains(adata, keys):
    phd_ms.tl.multiscale(adata, keys, num_domains=6)
    labels = phd_ms.tl.assign_domains(adata, [1, 2, 3])
    assert list(labels.categories) == ['1', '2', '3']
    assert not labels.isna().any()
    # Spots with no coreness above min_score take their nearest assigned neighbour's label.
    scores = adata.obsm['multiscale'][:, [1, 2, 3]]
    weak = scores.max(axis=1) <= 0.05
    strong_label = np.asarray(labels.codes)[~weak]
    assert np.array_equal(strong_label, scores[~weak].argmax(axis=1))


def test_plots(adata, keys, tmp_path):
    res = phd_ms.tl.multiscale(adata, keys, num_domains=3)
    sp = adata.obsm['spatial']
    phd_ms.pl.domain(res.coreness[:, 0], sp, marker=(0, 0), save=tmp_path / 'd.png')
    assert len(phd_ms.pl.domains(adata)) == 3
    phd_ms.pl.heterogeneity(res, sp)
    phd_ms.pl.heterogeneity(adata)
    phd_ms.pl.clusterings(adata, keys[:2], save_prefix=str(tmp_path / 'c_'))
    phd_ms.pl.persistence_diagram(res, annotate=2)
    phd_ms.pl.persistence_diagram(res.tree)
    phd_ms.pl.barcode(res.tree)
    assert (tmp_path / 'd.png').exists() and (tmp_path / 'c_r0.png').exists()


def test_benchmark(adata, keys):
    pytest.importorskip('ot')
    res = phd_ms.tl.multiscale(adata, keys)
    np.random.seed(0)
    out = phd_ms.bm.benchmark(adata.obs['truth'], res, adata.obsm['spatial'], nmi_iterations=200)
    assert len(out['wasserstein costs']) == len(adata.obs['truth'].cat.categories)
    assert 0 < out['nmi'] <= 1
    assert all(0 <= f < res.n_domains for f in out['nmi matches'])
    single = phd_ms.bm.benchmark(adata.obs['truth'], adata.obs['truth'], adata.obsm['spatial'],
                                 metrics=['wasserstein'])
    np.testing.assert_allclose(single['wasserstein costs'], 0, atol=1e-5)
    with pytest.raises(ValueError):
        phd_ms.bm.benchmark(adata.obs['truth'], res, adata.obsm['spatial'], metrics=['ari'])
