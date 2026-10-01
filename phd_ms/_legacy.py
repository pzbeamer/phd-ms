"""Deprecated v1 API (``phd_ms.tl.preprocess_leiden`` etc.), kept as thin wrappers.

These will be removed in a future release. Note that from v2.0 coreness scores
are computed from the full merge tree (see :mod:`phd_ms.core.domains`), so
``map_multiscale`` returns different values from v1.x.
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt

from .core import ClusterGraph, compute_domains


def _deprecated(old, new):
    warnings.warn(f'phd_ms.tl.{old} is deprecated and will be removed in a future release; '
                  f'use {new} instead.', DeprecationWarning, stacklevel=3)


def preprocess_leiden(input_file, output_file=None, emb='X_gst', plots=False,
                      resolution=np.linspace(start=0.05, stop=.95, num=10),
                      res_keys=None, ground_truth='cluster', neighbors=15, reflect=()):
    """Deprecated: read an h5ad file and run :func:`phd_ms.pp.leiden`."""
    _deprecated('preprocess_leiden', 'scanpy.read_h5ad + phd_ms.pp.leiden')
    import scanpy as sc
    from . import pp, pl
    if res_keys is None:
        res_keys = [f'leiden_{r:.3f}' for r in resolution]
    res_keys = list(res_keys)
    adata = sc.read_h5ad(input_file)
    pp.leiden(adata, resolutions=resolution, use_rep=emb, res_keys=res_keys, n_neighbors=neighbors)
    if output_file is not None:
        adata.write_h5ad(output_file)
    pp.reflect(adata, axes=tuple(reflect))
    if plots:
        keys = res_keys
        if ground_truth is not None and ground_truth in adata.obs:
            keys = [ground_truth] + res_keys
        pl.clusterings(adata, keys)
    return adata


def cluster_filtration(adata, res_keys, index='containment'):
    """Deprecated: returns ``(gudhi.SimplexTree, list of spot-index sets)``.

    Use :func:`phd_ms.tl.cluster_graph` (or :func:`phd_ms.tl.multiscale`).
    """
    _deprecated('cluster_filtration', 'phd_ms.tl.cluster_graph')
    from .tl import cluster_graph
    graph = cluster_graph(adata, res_keys, index=index)
    return graph.to_simplex_tree(), graph.clusters()


def map_multiscale(spatial, cluster_complex, clusterings, num_domains=0, filt=0, plots='on',
                   order='persistence'):
    """Deprecated: returns the coreness matrix (n_spots, n_domains).

    Use :func:`phd_ms.tl.multiscale`.
    """
    _deprecated('map_multiscale', 'phd_ms.tl.multiscale')
    from . import pl
    graph = ClusterGraph.from_simplex_tree(cluster_complex, clusterings, n_spots=len(spatial))
    result = compute_domains(graph, num_domains=num_domains or None, min_persistence=filt, order=order)
    if plots == 'on' and result.n_domains:
        for i in range(result.n_domains):
            pl.domain(result.coreness[:, i], spatial, title=f'{i}')
        pl.heterogeneity(result, spatial)
        plt.show()
    return result.coreness


def point_click_multiscale(spatial, cluster_complex, clusterings, filt=0, order='persistence', threshold=0.95):
    """Deprecated: use :func:`phd_ms.interactive.point_click`. Returns the coreness vectors shown."""
    _deprecated('point_click_multiscale', 'phd_ms.interactive.point_click')
    from .interactive import point_click
    graph = ClusterGraph.from_simplex_tree(cluster_complex, clusterings, n_spots=len(spatial))
    coreness = compute_domains(graph, min_persistence=filt, order=order).coreness
    return [coreness[:, i] for i in point_click(coreness, spatial, threshold=threshold)]


def ground_truth_benchmark(ground_truth, multiscale, spatial, plots=False, conversion_factor=1,
                           metrics=('wasserstein', 'nmi'), nmi_iterations=50000):
    """Deprecated: use :func:`phd_ms.bm.benchmark`."""
    _deprecated('ground_truth_benchmark', 'phd_ms.bm.benchmark')
    from .bm import benchmark
    out = benchmark(ground_truth, multiscale, spatial, metrics=metrics, conversion_factor=conversion_factor,
                    nmi_iterations=nmi_iterations, plots=plots)
    if 'nmi' in out:
        print(f"NMI: {out['nmi']}, MI: {out['mi']}")
    if plots:
        plt.show()
    return out


def construct_clustering(adata, domains, pers=None, plots=True, min_score=0.05):
    """Deprecated: use :func:`phd_ms.tl.assign_domains`."""
    _deprecated('construct_clustering', 'phd_ms.tl.assign_domains')
    from .tl import assign_domains
    labels = assign_domains(adata, domains, key='multiscale', min_score=min_score)
    if plots:
        spatial = np.asarray(adata.obsm['spatial'])
        cmap = plt.cm.Set1
        codes = labels.codes
        norm = plt.Normalize(codes.min(), codes.max())
        plt.figure()
        for c in np.unique(codes):
            idx = codes == c
            plt.scatter(spatial[idx, 0], spatial[idx, 1], color=cmap(norm(c)), edgecolors='none',
                        label=f'Feature {c + 1}')
        plt.legend()
        plt.show()
    return labels


def plot_multiscale(multiscale, spatial, title='', marker=None, save=''):
    """Deprecated: use :func:`phd_ms.pl.domain`."""
    _deprecated('plot_multiscale', 'phd_ms.pl.domain')
    from . import pl
    return pl.domain(multiscale, spatial, title=title, marker=marker, save=f'{save}.png' if save else None)


def plot_singlescale(adata, res_keys, spatial, title='res', marker=None, save=''):
    """Deprecated: use :func:`phd_ms.pl.clusterings`."""
    _deprecated('plot_singlescale', 'phd_ms.pl.clusterings')
    from . import pl
    return pl.clusterings(adata, res_keys, spatial=spatial, title='key' if title == 'res' else title,
                          marker=marker, save_prefix=save or None)


def plot_heterogeneity(domains, deaths, spatial):
    """Deprecated: use :func:`phd_ms.pl.heterogeneity`."""
    _deprecated('plot_heterogeneity', 'phd_ms.pl.heterogeneity')
    from .core import MultiscaleDomains
    from . import pl
    deaths = np.asarray(deaths, dtype=float)
    res = MultiscaleDomains(np.asarray(domains), np.arange(len(deaths)), np.zeros_like(deaths), deaths)
    ax = pl.heterogeneity(res, spatial)
    plt.show()
    return ax
