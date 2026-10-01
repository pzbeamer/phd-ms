"""Preprocessing: clusterings at multiple resolutions."""
import inspect

import numpy as np

FLAVORS = ('leidenalg', 'igraph')


def leiden(adata, resolutions=np.linspace(0.05, 0.95, 10), use_rep='X_gst', res_keys=None,
           n_neighbors=15, flavor='leidenalg', n_iterations=None, random_state=0,
           compute_neighbors=True):
    """Leiden clustering at several resolutions, stored in ``adata.obs`` (in place).

    Parameters
    ----------
    adata : AnnData
    resolutions : sequence of float
    use_rep : str
        Key in ``adata.obsm`` of the (spatially aware) embedding used for the kNN graph.
    res_keys : list of str, optional
        ``adata.obs`` keys to store each clustering. Defaults to ``leiden_{r:.3f}``.
    n_neighbors : int
    flavor : {'leidenalg', 'igraph'}
        Leiden backend. ``'leidenalg'`` (default) reproduces earlier PHD-MS
        results; ``'igraph'`` is much faster but gives different clusterings.
    n_iterations : int, optional
        Leiden iterations. Defaults to 5 for leidenalg and 2 for igraph.
    random_state : int
    compute_neighbors : bool
        Recompute the kNN graph from ``use_rep``. Set False to reuse an existing one.

    Returns
    -------
    list of str
        The keys written, in order of increasing resolution.
    """
    import scanpy as sc

    if flavor not in FLAVORS:
        raise ValueError(f'flavor must be one of {FLAVORS}, got {flavor!r}')
    resolutions = list(resolutions)
    if res_keys is None:
        res_keys = [f'leiden_{r:.3f}' for r in resolutions]
    res_keys = list(res_keys)
    if len(res_keys) != len(resolutions):
        raise ValueError(f'Got {len(resolutions)} resolutions but {len(res_keys)} res_keys')
    if n_iterations is None:
        n_iterations = 5 if flavor == 'leidenalg' else 2

    supports_flavor = 'flavor' in inspect.signature(sc.tl.leiden).parameters
    if compute_neighbors:
        sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=n_neighbors)
    for r, key in zip(resolutions, res_keys):
        kwargs = dict(key_added=key, resolution=r, n_iterations=n_iterations, directed=False,
                      random_state=random_state)
        if supports_flavor:
            kwargs['flavor'] = flavor
        elif flavor == 'igraph':
            raise ValueError("flavor='igraph' requires scanpy >= 1.10")
        sc.tl.leiden(adata, **kwargs)

    order = np.argsort(resolutions, kind='stable')
    return [res_keys[i] for i in order]


def reflect(adata, axes=('y',), key='spatial'):
    """Flip spatial axes of ``adata.obsm[key]`` in place (e.g. to match image orientation)."""
    for axis in axes:
        if axis not in ('x', 'y'):
            raise ValueError(f"axes entries must be 'x' or 'y', got {axis!r}")
        col = 0 if axis == 'x' else 1
        adata.obsm[key][:, col] = -adata.obsm[key][:, col]
    return adata
