"""Plotting."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logit

from .core import MultiscaleDomains, MergeTree

# Plotly's default qualitative palette, used for hard clusterings.
CLUSTER_COLORS = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A',
                  '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52']


def _ax(ax, figsize=None):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _spatial_axes(ax):
    ax.axis('off')
    ax.set_aspect('equal')


def domain(coreness, spatial, title='', marker=None, ax=None, save=None, s=25):
    """Coreness of one domain on a logit colour scale.

    Parameters
    ----------
    coreness : np.ndarray, shape (n_spots,)
    spatial : np.ndarray, shape (n_spots, 2)
    title : str
    marker : (x, y), optional
        Location to mark with a star.
    ax : matplotlib Axes, optional
    save : str, optional
        File path to save the figure to.
    """
    ax = _ax(ax)
    c = np.asarray(coreness) * .99996 + .00002  # keep logit finite
    idx = np.argsort(c)
    sc = ax.scatter(spatial[idx, 0], spatial[idx, 1], c=logit(c[idx]), cmap='coolwarm', s=s, linewidths=.1)
    ax.figure.colorbar(sc, ax=ax).ax.set_ylabel('logit(coreness)')
    if marker is not None:
        ax.scatter(marker[0], marker[1], c='k', s=60, linewidths=.1, marker='*')
    ax.set_title(title)
    _spatial_axes(ax)
    if save:
        ax.figure.savefig(save, bbox_inches='tight')
    return ax


def domains(data, spatial=None, indices=None, key='multiscale', spatial_key='spatial', **kwargs):
    """Plot several domains, one figure each.

    ``data`` is a :class:`MultiscaleDomains`, a coreness matrix, or an AnnData
    processed by :func:`phd_ms.tl.multiscale`.
    """
    coreness, spatial = _coreness_and_spatial(data, spatial, key, spatial_key)
    if indices is None:
        indices = range(coreness.shape[1])
    title = kwargs.pop('title', 'Domain {i}')
    return [domain(coreness[:, i], spatial, title=title.format(i=i), **kwargs) for i in indices]


def heterogeneity(data, spatial=None, key='multiscale', spatial_key='spatial', ax=None, save=None):
    """Persistence-weighted sum of coreness at each spot."""
    from .tl import heterogeneity as compute
    if isinstance(data, MultiscaleDomains):
        h = data.heterogeneity()
        if spatial is None:
            raise ValueError('spatial coordinates are required')
    else:
        h = compute(data, key=key)
        spatial = np.asarray(data.obsm[spatial_key]) if spatial is None else spatial
    ax = _ax(ax)
    idx = np.argsort(h)
    sc = ax.scatter(spatial[idx, 0], spatial[idx, 1], c=h[idx], cmap='coolwarm', s=30, linewidths=.5)
    ax.figure.colorbar(sc, ax=ax).ax.set_ylabel('heterogeneity')
    ax.set_title('Heterogeneity scores')
    _spatial_axes(ax)
    if save:
        ax.figure.savefig(save, bbox_inches='tight')
    return ax


def clusterings(adata, keys, spatial=None, spatial_key='spatial', title='key', marker=None,
                save_prefix=None, s=7):
    """Plot hard clusterings from ``adata.obs``, one figure per key.

    ``title='key'`` titles each plot with its key; any other string is used verbatim.
    ``save_prefix`` saves each figure to ``{save_prefix}{key without 'leiden_'}.png``.
    """
    spatial = np.asarray(adata.obsm[spatial_key]) if spatial is None else spatial
    axes = []
    for key in keys:
        labels = adata.obs[key]
        codes = np.asarray(labels.cat.codes)
        ax = _ax(None, figsize=(3, 3))
        for j in range(len(labels.cat.categories)):
            idx = codes == j
            ax.scatter(spatial[idx, 0], spatial[idx, 1], s=s,
                       c=CLUSTER_COLORS[j % len(CLUSTER_COLORS)], linewidths=.5)
        if marker is not None:
            ax.scatter(marker[0], marker[1], c='k', s=15, linewidths=.1, marker='*')
        ax.set_title(key if title == 'key' else title)
        ax.axis('off')
        if save_prefix:
            ax.figure.savefig(f"{save_prefix}{key.replace('leiden_', '')}.png", bbox_inches='tight')
        axes.append(ax)
    return axes


def persistence_diagram(data, max_value=1.0, ax=None, annotate=0, save=None):
    """Birth-death diagram. Essential classes are drawn at ``max_value``.

    ``data`` is a :class:`MultiscaleDomains` (only its domains are drawn) or a
    :class:`MergeTree` (all nodes). ``annotate`` labels the n most persistent points.
    """
    if isinstance(data, MultiscaleDomains):
        birth, death = data.birth, data.death
    elif isinstance(data, MergeTree):
        birth, death = data.birth, np.where(np.isinf(data.death), max_value, data.death)
    else:
        raise TypeError('data must be MultiscaleDomains or MergeTree')
    ax = _ax(ax, figsize=(4, 4))
    lim = max(max_value, float(np.max(death)) if len(death) else max_value) * 1.05
    ax.plot([0, lim], [0, lim], c='0.6', lw=1, zorder=0)
    ax.scatter(birth, death, s=18, c='C0')
    order = np.argsort(-(death - birth), kind='stable')
    for rank, i in enumerate(order[:annotate]):
        ax.annotate(str(rank), (birth[i], death[i]), textcoords='offset points', xytext=(4, 2), fontsize=8)
    ax.set_xlim(-0.02 * lim, lim)
    ax.set_ylim(-0.02 * lim, lim)
    ax.set_xlabel('birth')
    ax.set_ylabel('death')
    ax.set_aspect('equal')
    if save:
        ax.figure.savefig(save, bbox_inches='tight')
    return ax


def barcode(data, max_value=1.0, ax=None, save=None):
    """Persistence barcode, most persistent first."""
    if isinstance(data, MultiscaleDomains):
        birth, death = data.birth, data.death
    else:
        birth, death = data.birth, np.where(np.isinf(data.death), max_value, data.death)
    order = np.argsort(-(death - birth), kind='stable')
    ax = _ax(ax, figsize=(5, 4))
    ax.hlines(np.arange(len(order)), birth[order], death[order], color='C3', lw=2)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xlabel('filtration value')
    if save:
        ax.figure.savefig(save, bbox_inches='tight')
    return ax


def _coreness_and_spatial(data, spatial, key, spatial_key):
    if isinstance(data, MultiscaleDomains):
        coreness = data.coreness
    elif isinstance(data, np.ndarray):
        coreness = data
    else:
        coreness = np.asarray(data.obsm[key])
        if spatial is None:
            spatial = np.asarray(data.obsm[spatial_key])
    if spatial is None:
        raise ValueError('spatial coordinates are required')
    return coreness, np.asarray(spatial)
