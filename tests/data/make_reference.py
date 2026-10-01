"""Regenerate ``v1_reference.npz``: synthetic labelings plus outputs of phd_ms v1.3.

Run with phd_ms 1.3 importable (e.g. ``pip install phd_ms==1.3``):

    python tests/data/make_reference.py

The labelings are stored in the file, so tests don't depend on the RNG.
"""
import os

import numpy as np
import pandas as pd
import anndata as ad
import phd_ms
from phd_ms._utils import simplex_tree_to_graph, union_find_persistence


def labelings(n=400, ks=(3, 5, 8, 12, 16, 24), noise=25.0, seed=0):
    rng = np.random.default_rng(seed)
    spatial = rng.uniform(0, 100, (n, 2))
    labels = []
    for k in ks:  # coarse -> fine
        centers = rng.uniform(0, 100, (k, 2))
        d = ((spatial[:, None] - centers[None]) ** 2).sum(-1) + rng.normal(0, noise ** 2, (n, k))
        labels.append(np.argmin(d, axis=1))
    return spatial, np.array(labels)


if __name__ == '__main__':
    spatial, labels = labelings()
    keys = [f'r{i}' for i in range(len(labels))]
    adata = ad.AnnData(np.zeros((len(spatial), 1), dtype=np.float32))
    adata.obsm['spatial'] = spatial
    for key, lab in zip(keys, labels):
        k = lab.max() + 1
        adata.obs[key] = pd.Categorical([str(x) for x in lab], categories=[str(x) for x in range(k)])
    out = {'spatial': spatial, 'labels': labels}
    for index in ('containment', 'jaccard'):
        st, clusters = phd_ms.tl.cluster_filtration(adata, list(keys), index=index)
        vertex_values, edges = simplex_tree_to_graph(st)
        diagram, members = union_find_persistence(vertex_values, edges)
        out[f'{index}_edges'] = np.array(sorted(edges))
        out[f'{index}_death'] = np.array([d[2] for d in diagram])
        out[f'{index}_cluster_sizes'] = np.array([len(c) for c in clusters])
        out[f'{index}_component_sizes'] = np.array([len(m) for m in members])
    np.savez_compressed(os.path.join(os.path.dirname(__file__), 'v1_reference.npz'), **out)
    print({k: v.shape for k, v in out.items()})
