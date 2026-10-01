"""PHD-MS: persistent homology for multiscale tissue domains.

Pipeline
--------
1. :func:`preprocess_leiden` -- Leiden clusterings at several resolutions.
2. :func:`cluster_filtration` -- the cluster graph: one vertex per cluster, an
   edge between overlapping clusters at neighbouring resolutions, weighted by
   ``1 - overlap``.
3. :func:`map_multiscale` -- 0-dimensional persistence of the cluster graph;
   each persistent component becomes a multiscale domain with a per-spot
   coreness score.
"""
import numpy as np
import pandas as pd
import scanpy as sc
import gudhi as gd
import ot
import matplotlib.pyplot as plt
from scipy.special import logit

from .._utils import (leiden, simplex_tree_to_graph, union_find_persistence, get_sub_features,
                      clusters_to_distribution, nmi_metric, wasserstein_metric)

# Plotly's default qualitative palette, used for single-scale cluster plots.
_CLUSTER_COLORS = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A',
                   '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52']


def preprocess_leiden(input_file, output_file=None, emb='X_gst', plots=False,
                      resolution=np.linspace(start=0.05, stop=.95, num=10),
                      res_keys=None, ground_truth='cluster', neighbors=15, reflect=()):
    """Compute Leiden clusterings at several resolutions for a dataset.

    Parameters
    ----------
    input_file : str
        Path to an ``.h5ad`` file.
    output_file : str, optional
        If given, the AnnData with clusterings is written here.
    emb : str
        Key in ``adata.obsm`` of the (spatially aware) embedding to cluster.
    plots : bool
        Plot each clustering (and the ground truth, if present).
    resolution : sequence of float
        Leiden resolution parameters.
    res_keys : list of str, optional
        Keys in ``adata.obs`` to store clusterings. Defaults to ``leiden_{r:.3f}``.
    ground_truth : str or None
        Key in ``adata.obs`` of ground-truth labels (only used for plotting).
    neighbors : int
        Number of neighbours for the kNN graph.
    reflect : iterable of {'x', 'y'}
        Flip these spatial axes (in the returned object only, for plotting).

    Returns
    -------
    AnnData with clusters in ``adata.obs[res_keys[i]]``.
    """
    if res_keys is None:
        res_keys = [f'leiden_{r:.3f}' for r in resolution]
    res_keys = list(res_keys)
    adata = sc.read_h5ad(input_file)

    leiden(adata, res=resolution, embedding=emb, res_keys=res_keys, ground_truth=ground_truth,
           scores=False, neighbors=neighbors)
    if output_file is not None:
        adata.write_h5ad(output_file)

    for axis in reflect:
        if axis not in ('x', 'y'):
            raise ValueError(f"reflect entries must be 'x' or 'y', got {axis!r}")
        col = 0 if axis == 'x' else 1
        adata.obsm['spatial'][:, col] = -adata.obsm['spatial'][:, col]

    if plots:
        keys = res_keys
        if ground_truth is not None and ground_truth in adata.obs:
            keys = [ground_truth] + res_keys
        plot_singlescale(adata, keys, adata.obsm['spatial'])
    return adata


def cluster_filtration(adata, res_keys, index='containment'):
    """Build the cluster graph as a gudhi SimplexTree.

    Vertices are clusters, numbered consecutively from the finest resolution
    (largest Leiden resolution) to the coarsest; within a resolution, clusters
    follow the order of ``adata.obs[key].cat.categories``. An edge joins each
    fine cluster to each overlapping cluster at the next coarser resolution.
    All vertices have filtration value 0.

    Parameters
    ----------
    adata : AnnData
    res_keys : list of str
        Keys in ``adata.obs`` of the clusterings, ordered from coarse to fine
        (increasing resolution). Not modified.
    index : {'containment', 'jaccard'}
        Edge weight between fine cluster F and coarse cluster C:
        ``1 - |F & C| / |F|`` (containment) or ``1 - |F & C| / |F | C|`` (Jaccard).

    Returns
    -------
    cluster_complex : gudhi.SimplexTree
    clusters : list of set of int
        ``clusters[v]`` is the set of spot indices in vertex ``v``'s cluster.
    """
    if index not in ('containment', 'jaccard'):
        raise ValueError(f"index must be 'containment' or 'jaccard', got {index!r}")

    keys = list(res_keys)[::-1]  # finest first
    codes = [np.asarray(adata.obs[k].cat.codes) for k in keys]
    sizes = [len(adata.obs[k].cat.categories) for k in keys]
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    clusters = [set(np.flatnonzero(c == j).tolist()) for c, n in zip(codes, sizes) for j in range(n)]

    cluster_complex = gd.SimplexTree()
    for v in range(offsets[-1]):
        cluster_complex.insert([v], 0)

    print('Constructing filtration...')
    for level in range(len(keys) - 1):
        fine, coarse = codes[level], codes[level + 1]
        n_fine, n_coarse = sizes[level], sizes[level + 1]
        labelled = (fine >= 0) & (coarse >= 0)
        counts = np.zeros((n_fine, n_coarse), dtype=np.int64)
        np.add.at(counts, (fine[labelled], coarse[labelled]), 1)
        fine_sizes = np.bincount(fine[fine >= 0], minlength=n_fine)
        coarse_sizes = np.bincount(coarse[coarse >= 0], minlength=n_coarse)

        for j, k in zip(*np.nonzero(counts)):
            inter = int(counts[j, k])
            if index == 'containment':
                filt = 1 - inter / int(fine_sizes[j])
            else:
                filt = 1 - inter / (int(fine_sizes[j]) + int(coarse_sizes[k]) - inter)
            cluster_complex.insert([int(offsets[level] + j), int(offsets[level + 1] + k)], filt)

    return cluster_complex, clusters


def _domain_persistence(cluster_complex):
    """Persistence diagram and component members for the cluster graph.

    The essential (never-dying) component is assigned death 1.
    """
    vertex_values, edges = simplex_tree_to_graph(cluster_complex)
    diagram, components = union_find_persistence(vertex_values, edges, final_value=1.0)
    for d in diagram:
        if np.isinf(d[2]):
            d[2] = 1
    return diagram, components


def map_multiscale(spatial, cluster_complex, clusterings, num_domains=0, filt=0, plots='on',
                   order='persistence'):
    """Compute multiscale domains and their per-spot coreness scores.

    Parameters
    ----------
    spatial : np.ndarray, shape (n_spots, 2)
        Spatial coordinates.
    cluster_complex : gudhi.SimplexTree
        Output of :func:`cluster_filtration`.
    clusterings : list of set of int
        Output of :func:`cluster_filtration`.
    num_domains : int
        Number of domains to return/plot; 0 means all.
    filt : float
        Discard domains whose death value is below this.
    plots : {'on', 'off'}
        Plot each domain and the heterogeneity map.
    order : {'persistence', 'size', 'size-persistence'}
        Ordering of the output domains: by death value (default), by the norm of
        the coreness vector, or by their product.

    Returns
    -------
    domains : np.ndarray, shape (n_spots, num_domains)
        Coreness score in [0, 1] of each spot in each domain.
    """
    if order not in ('persistence', 'size', 'size-persistence'):
        raise ValueError(f"order must be 'persistence', 'size' or 'size-persistence', got {order!r}")

    diagram, components = _domain_persistence(cluster_complex)

    # Sort by death value, most persistent first.
    diagram, components = map(list, zip(*sorted(zip(diagram, components),
                                                key=lambda x: x[0][2], reverse=True)))
    if filt > 0:
        keep = next((i for i, d in enumerate(diagram) if d[2] < filt), len(diagram))
        diagram, components = diagram[:keep], components[:keep]
    deaths = np.array([d[2] for d in diagram])

    n_spots = len(spatial)
    cluster_masks = []
    for c in clusterings:
        mask = np.zeros(n_spots, dtype=bool)
        mask[list(c)] = True
        cluster_masks.append(mask)

    domains = []
    for comp, death in zip(components, deaths):
        # The domain and the components that merged into it, by decreasing death.
        feature = set(comp)
        feature_list = get_sub_features(components, diagram, feature, [(feature, death)])
        feature_list = sorted(feature_list, key=lambda x: x[1], reverse=True)

        # Coreness: the smallest death value of a sub-feature containing the spot.
        coreness = np.full(n_spots, 1.001)
        seen = np.zeros(n_spots, dtype=bool)
        for subset, value in reversed(feature_list):
            spots = np.zeros(n_spots, dtype=bool)
            for clust in subset:
                spots |= cluster_masks[clust]
            coreness[spots & ~seen] = value
            seen |= spots

        # Rescale so that 1 = core of the domain, 0 = outside.
        lo, hi = np.min(coreness), np.max(coreness)
        if hi - lo != 0:
            coreness = 1 - (coreness - lo) / (hi - lo)
        domains.append(coreness)

    if order == 'size':
        perm = sorted(range(len(domains)), key=lambda i: np.linalg.norm(domains[i]), reverse=True)
    elif order == 'size-persistence':
        s = [np.linalg.norm(domains[i]) * deaths[i] for i in range(len(domains))]
        perm = sorted(range(len(domains)), key=lambda i: s[i], reverse=True)
    else:
        perm = list(range(len(domains)))
    domains = [domains[i] for i in perm]
    deaths = deaths[perm]

    if num_domains == 0 or num_domains > len(domains):
        num_domains = len(domains)
    domains = np.array(domains[:num_domains]).T.reshape(len(spatial), num_domains)
    deaths = deaths[:num_domains]

    if plots == 'on' and num_domains > 0:
        for i in range(num_domains):
            plot_multiscale(domains[:, i], spatial, title=f'{i}')
        plot_heterogeneity(domains, deaths, spatial)

    return domains


def plot_heterogeneity(domains, deaths, spatial):
    """Plot the persistence-weighted sum of coreness scores at each spot."""
    h = domains @ deaths - 1
    idx = np.argsort(h)
    plt.figure()
    plt.title('Heterogeneity scores')
    plt.scatter(spatial[idx, 0], spatial[idx, 1], c=h[idx], cmap='coolwarm', s=30, linewidths=.5)
    cbar = plt.colorbar()
    cbar.ax.set_ylabel('heterogeneity')
    ax = plt.gca()
    ax.axis('off')
    ax.set_aspect('equal')
    plt.show()


def point_click_multiscale(spatial, cluster_complex, clusterings, filt=0, order='persistence',
                           threshold=0.95):
    """Interactively select spots and show the multiscale domains they belong to.

    Click a spot, close the window, and every domain with coreness above
    ``threshold`` at that spot is plotted. Repeat until 'E' is entered.

    Returns
    -------
    list of np.ndarray
        Coreness vectors of every domain that was shown.
    """
    from mpl_point_clicker import clicker

    domains = map_multiscale(spatial, cluster_complex, clusterings, num_domains=0, filt=filt,
                             plots='off', order=order)
    shown = []
    while True:
        with plt.rc_context({'font.size': 25}):
            fig, ax = plt.subplots(figsize=(15, 15))
            ax.scatter(spatial[:, 0], spatial[:, 1], c='k', s=100)
            ax.set_title('Click once to specify spot. Close to visualize domains')
            ax.xaxis.set_ticklabels([])
            ax.yaxis.set_ticklabels([])
            klicker = clicker(ax, ['spot'], markers=['*'], markersize=30, colors=['red'])
            fig.tight_layout()
            plt.show()
        xy = klicker.get_positions()['spot']

        if len(xy) == 0:
            print('No spot selected.')
        else:
            spot = np.argmin((spatial[:, 0] - xy[-1][0]) ** 2 + (spatial[:, 1] - xy[-1][1]) ** 2)
            for d in domains.T:
                if d[spot] > threshold:
                    shown.append(d)
                    plot_multiscale(d, spatial, marker=xy[-1])
            plt.show()

        if input('Press E to exit, or Enter to pick another spot: ').strip().upper() == 'E':
            return shown


def ground_truth_benchmark(ground_truth, multiscale, spatial, plots=False, conversion_factor=1,
                           metrics=('wasserstein', 'nmi'), nmi_iterations=50000):
    """Compare multiscale (or single-scale) domains with a ground-truth clustering.

    Parameters
    ----------
    ground_truth : pd.Series (categorical)
    multiscale : np.ndarray (n_spots, n_domains) of coreness scores, or pd.Series of labels
    spatial : np.ndarray, shape (n_spots, 2)
    plots : bool
        Plot matched ground-truth and multiscale domains.
    conversion_factor : float
        Scale applied to spatial coordinates (to report distances in physical units).
    metrics : iterable of {'wasserstein', 'nmi'}
    nmi_iterations : int
        Iterations of the randomized NMI search (uses ``np.random``).

    Returns
    -------
    dict with keys 'wasserstein costs', 'wasserstein matches', 'nmi', 'nmi matches', 'mi'
    (for the metrics requested).
    """
    ground_truth_distributions, gmat = clusters_to_distribution(ground_truth)
    multiscale_distributions, mmat = clusters_to_distribution(multiscale)
    output = {}
    for metric in metrics:
        if metric == 'wasserstein':
            dmat = ot.dist(spatial * conversion_factor, spatial * conversion_factor, metric='euclidean')
            costs, matches = wasserstein_metric(ground_truth_distributions, multiscale_distributions, dmat)
            if plots:
                for j in range(len(costs)):
                    plot_multiscale(gmat[:, j], spatial, title=f'Ground truth domain {j}')
                    plot_multiscale(mmat[:, matches[j]], spatial, title=f'Best Wasserstein match {j}')
                plt.show()
            output['wasserstein costs'] = costs
            output['wasserstein matches'] = matches

        elif metric == 'nmi':
            mi, nmi, nmi_feats = nmi_metric(gmat, mmat, nmi_iterations)
            print(f'NMI: {nmi}, MI: {mi}')
            if plots:
                for j in range(len(nmi_feats)):
                    plot_multiscale(mmat[:, nmi_feats[j]], spatial, title=f'NMI domain {j}')
                plt.show()
            output['nmi'] = nmi
            output['nmi matches'] = nmi_feats
            output['mi'] = mi
        else:
            raise ValueError(f"Unknown metric {metric!r}")
    return output


def construct_clustering(adata, domains, pers=None, plots=True, min_score=0.05):
    """Turn a set of multiscale domains into a hard clustering.

    Each spot is assigned to the domain (among ``domains``) with the highest
    score in ``adata.obsm['multiscale']``. Spots whose best score is at most
    ``min_score`` take the label of the nearest assigned spot.

    Parameters
    ----------
    adata : AnnData
        With ``obsm['multiscale']`` (output of :func:`map_multiscale`) and ``obsm['spatial']``.
    domains : list of int
        Columns of ``adata.obsm['multiscale']`` to use.
    pers : ignored
        Kept for backward compatibility.
    plots : bool
        Plot the resulting clustering.
    min_score : float

    Returns
    -------
    pd.Categorical with labels '1'..'len(domains)'.
    """
    spatial = np.asarray(adata.obsm['spatial'])
    scores = np.asarray(adata.obsm['multiscale'])[:, list(domains)]
    unassigned_label = len(domains) + 2
    category = np.where(scores.max(axis=1) > min_score, scores.argmax(axis=1) + 1, unassigned_label)

    # Unassigned spots take the label of the nearest assigned spot.
    unassigned = np.flatnonzero(category == unassigned_label)
    candidates = spatial.astype(float).copy()
    candidates[unassigned] = 10 ** 10
    for start in range(0, len(unassigned), 512):
        chunk = unassigned[start:start + 512]
        d2 = ((candidates[None, :, 0] - spatial[chunk, None, 0]) ** 2
              + (candidates[None, :, 1] - spatial[chunk, None, 1]) ** 2)
        category[chunk] = category[np.argmin(d2, axis=1)]

    if plots:
        plt.figure()
        cmap = plt.cm.Set1
        norm = plt.Normalize(category.min(), category.max())
        for label in np.unique(category):
            idx = category == label
            plt.scatter(spatial[idx, 0], spatial[idx, 1], color=cmap(norm(label)),
                        edgecolors='none', label=f'Feature {label}')
        plt.legend()
        plt.show()

    return pd.Categorical([str(c) for c in category],
                          categories=[str(i) for i in range(1, len(domains) + 1)])


def plot_multiscale(multiscale, spatial, title='', marker=None, save=''):
    """Plot coreness scores of one domain on a logit colour scale.

    Parameters
    ----------
    multiscale : np.ndarray, shape (n_spots,)
    spatial : np.ndarray, shape (n_spots, 2)
    title : str
    marker : (x, y), optional
        Location to mark with a star.
    save : str
        If non-empty, save the figure to ``{save}.png``.
    """
    # Squeeze into (0, 1) so that logit is finite.
    c = np.asarray(multiscale) * .99996 + .00002
    idx = np.argsort(c)

    plt.figure()
    plt.title(title)
    plt.scatter(spatial[idx, 0], spatial[idx, 1], c=logit(c[idx]), cmap='coolwarm', s=25, linewidths=.1)
    cbar = plt.colorbar()
    cbar.ax.set_ylabel('logit(coreness)')
    if marker is not None:
        plt.scatter(marker[0], marker[1], c='k', s=60, edgecolors='k', linewidths=.1, marker='*')

    ax = plt.gca()
    ax.axis('off')
    ax.set_aspect('equal')
    if save:
        plt.savefig(f'{save}.png', bbox_inches='tight')


def plot_singlescale(adata, res_keys, spatial, title='res', marker=None, save=''):
    """Plot one or more hard clusterings stored in ``adata.obs``.

    Parameters
    ----------
    adata : AnnData
    res_keys : list of str
        Keys in ``adata.obs`` to plot (one figure each).
    spatial : np.ndarray, shape (n_spots, 2)
    title : str
        'res' to title each plot with its key; any other non-empty string is used verbatim.
    marker : (x, y), optional
        Location to mark with a star.
    save : str
        If non-empty, save each figure to ``{save}{key without 'leiden_'}.png``.
    """
    for res in res_keys:
        labels = adata.obs[res]
        codes = np.asarray(labels.cat.codes)
        plt.figure(figsize=(3, 3))
        if title == 'res':
            plt.title(res)
        elif title:
            plt.title(title)
        for j in range(len(labels.cat.categories)):
            idx = codes == j
            plt.scatter(spatial[idx, 0], spatial[idx, 1], s=7,
                        c=_CLUSTER_COLORS[j % len(_CLUSTER_COLORS)], linewidths=.5)
        if marker is not None:
            plt.scatter(marker[0], marker[1], c='k', s=15, edgecolors='k', linewidths=.1, marker='*')
        plt.gca().axis('off')
        if save:
            suffix = res.replace('leiden_', '')
            plt.savefig(f'{save}{suffix}.png', bbox_inches='tight')
