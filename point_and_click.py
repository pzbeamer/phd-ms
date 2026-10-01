"""Point-and-click interface for PHD-MS.

Run this file, click a spot in the window that opens, then close the window to
see every multiscale domain containing that spot. Enter 'E' in the terminal to
exit.
"""
import numpy as np
import scanpy as sc
import phd_ms

## Necessary parameters
# Change this line to the file with input data
DATA = '/home/pbeamer/Documents/h5ad/graphst/visium_hne_graphst.h5ad'

## Optional parameters (don't change these unless you know what you're doing.)
# Key in adata.obsm of the embedding to cluster
EMBEDDING = 'X_gst'
# Leiden resolutions
RESOLUTIONS = np.linspace(start=0.15, stop=.95, num=8)
# Filtration index ('jaccard' or 'containment')
INDEX = 'containment'


def main(data, embedding, resolutions, index):
    adata = sc.read_h5ad(data)
    keys = phd_ms.pp.leiden(adata, resolutions=resolutions, use_rep=embedding)
    print('Clustering complete. (1/3)')
    phd_ms.tl.multiscale(adata, keys, index=index)
    print('Multiscale domains computed. (2/3)')
    phd_ms.interactive.point_click(adata)
    print('Done. (3/3)')


if __name__ == '__main__':
    main(DATA, EMBEDDING, RESOLUTIONS, INDEX)
