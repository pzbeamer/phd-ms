"""Multi-resolution Leiden clustering."""
import numpy as np
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score


def leiden(adata, res=np.linspace(start=0.2, stop=1.2, num=6), scores=False, embedding='X_gst',
           res_keys=None, ground_truth='cluster', neighbors=15):
    """Run Leiden clustering at several resolutions (in place).

    Parameters
    ----------
    adata : AnnData
    res : sequence of float
        Leiden resolution parameters.
    scores : bool
        Print number of clusters, AMI and ARI against ``adata.obs[ground_truth]``.
    embedding : str
        Key in ``adata.obsm`` used to build the neighbour graph.
    res_keys : list of str, optional
        Keys in ``adata.obs`` to store each clustering. Defaults to ``leiden_{res:.3f}``.
    ground_truth : str or None
        Key in ``adata.obs`` of ground-truth labels (only used if ``scores``).
    neighbors : int
        Number of neighbours for the kNN graph.
    """
    if not res_keys:
        res_keys = [f'leiden_{r:.3f}' for r in res]
    if len(res_keys) != len(res):
        raise ValueError(f'Got {len(res)} resolutions but {len(res_keys)} res_keys')
    sc.pp.neighbors(adata, use_rep=embedding, n_neighbors=neighbors)

    for r, key in zip(res, res_keys):
        sc.tl.leiden(adata, key_added=key, resolution=r, n_iterations=5, directed=False)
        if scores:
            truth = adata.obs[ground_truth] if ground_truth is not None else None
            print(f'{key}: (n_clusters, AMI, ARI) =', cluster_metrics(adata.obs[key], truth=truth))

    return adata


def cluster_metrics(cluster, truth=None):
    """Number of clusters, and AMI/ARI against ``truth`` if given."""
    n_clusters = len(cluster.cat.categories)
    if truth is None:
        return n_clusters
    l1, l2 = truth.cat.codes, cluster.cat.codes
    return n_clusters, adjusted_mutual_info_score(l1, l2), adjusted_rand_score(l1, l2)
