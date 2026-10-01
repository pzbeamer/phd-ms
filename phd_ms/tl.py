"""AnnData-level tools: build the cluster graph and compute multiscale domains."""
import numpy as np
import pandas as pd

from .core import ClusterGraph, compute_domains, MultiscaleDomains

__all__ = ['cluster_graph', 'multiscale', 'heterogeneity', 'assign_domains']


def cluster_graph(adata, res_keys, index='containment'):
    """Build the cluster graph from clusterings stored in ``adata.obs``.

    Parameters
    ----------
    adata : AnnData
    res_keys : list of str
        Keys of the clusterings, ordered from coarse to fine (increasing
        resolution), as returned by :func:`phd_ms.pp.leiden`. Nodes are numbered
        from the finest clustering to the coarsest.
    index : {'containment', 'jaccard'}

    Returns
    -------
    ClusterGraph
    """
    keys = list(res_keys)[::-1]
    return ClusterGraph.from_labelings([adata.obs[k] for k in keys], layer_names=keys, index=index)


def multiscale(adata, res_keys, index='containment', num_domains=None, min_persistence=0.0,
               order='persistence', key_added='multiscale'):
    """Compute multiscale domains from multi-resolution clusterings.

    Writes ``adata.obsm[key_added]`` (coreness, spots x domains) and
    ``adata.uns[key_added]`` (per-domain birth, death, persistence, root
    cluster, and the parameters used).

    Parameters
    ----------
    adata : AnnData
    res_keys : list of str
        Clusterings, coarse to fine (see :func:`cluster_graph`).
    index : {'containment', 'jaccard'}
    num_domains : int, optional
        Keep at most this many domains (all by default).
    min_persistence : float
        Drop domains less persistent than this.
    order : {'persistence', 'size', 'size-persistence'}
    key_added : str or None
        Where to store results; ``None`` to only return them.

    Returns
    -------
    MultiscaleDomains
    """
    graph = cluster_graph(adata, res_keys, index=index)
    result = compute_domains(graph, num_domains=num_domains, min_persistence=min_persistence, order=order)
    if key_added is not None:
        adata.obsm[key_added] = result.coreness
        layers = graph.node_layer[result.roots]
        adata.uns[key_added] = {
            'birth': result.birth, 'death': result.death, 'persistence': result.persistence,
            'root': result.roots,
            'root_key': np.array([graph.layer_names[i] for i in layers], dtype=object),
            'root_label': np.array([str(x) for x in graph.node_label[result.roots]], dtype=object),
            'params': {'res_keys': list(res_keys), 'index': index, 'order': order,
                       'min_persistence': min_persistence},
        }
    return result


def heterogeneity(data, key='multiscale'):
    """Persistence-weighted sum of coreness per spot.

    ``data`` is a :class:`MultiscaleDomains` or an AnnData processed by :func:`multiscale`.
    """
    if isinstance(data, MultiscaleDomains):
        return data.heterogeneity()
    return np.asarray(data.obsm[key]) @ np.asarray(data.uns[key]['persistence'])


def assign_domains(adata, domains=None, key='multiscale', min_score=0.05, spatial_key='spatial'):
    """Turn multiscale domains into a hard clustering.

    Each spot gets the domain (among ``domains``) in which it has the highest
    coreness. Spots whose best coreness is at most ``min_score`` take the label
    of the nearest assigned spot.

    Parameters
    ----------
    adata : AnnData
        With coreness scores in ``adata.obsm[key]``.
    domains : list of int, optional
        Columns of ``adata.obsm[key]`` to use (all by default).
    key : str
    min_score : float
    spatial_key : str

    Returns
    -------
    pd.Categorical with labels ``'1'..str(len(domains))``.
    """
    scores = np.asarray(adata.obsm[key])
    if domains is None:
        domains = range(scores.shape[1])
    domains = list(domains)
    spatial = np.asarray(adata.obsm[spatial_key], dtype=float)
    return _assign(scores[:, domains], spatial, min_score)


def _assign(scores, spatial, min_score):
    n_dom = scores.shape[1]
    label = scores.argmax(axis=1) + 1
    assigned = scores.max(axis=1) > min_score
    todo = np.flatnonzero(~assigned)
    ref = np.flatnonzero(assigned)
    if len(todo) and len(ref):
        for start in range(0, len(todo), 512):
            chunk = todo[start:start + 512]
            d2 = ((spatial[ref, None, 0] - spatial[None, chunk, 0]) ** 2
                  + (spatial[ref, None, 1] - spatial[None, chunk, 1]) ** 2)
            label[chunk] = label[ref[np.argmin(d2, axis=0)]]
    elif len(todo):
        label[todo] = 0
    return pd.Categorical([str(x) if x > 0 else None for x in label],
                          categories=[str(i) for i in range(1, n_dom + 1)])


# Deprecated v1 API, kept for backward compatibility.
from ._legacy import (  # noqa: E402,F401
    preprocess_leiden, cluster_filtration, map_multiscale, point_click_multiscale,
    ground_truth_benchmark, construct_clustering, plot_multiscale, plot_singlescale,
    plot_heterogeneity,
)
