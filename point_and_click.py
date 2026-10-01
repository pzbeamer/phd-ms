"""Point-and-click interface for PHD-MS.

Run this file, click a spot in the window that opens, then close the window to
see every multiscale domain containing that spot. Enter 'E' in the terminal to
exit.
"""
import numpy as np
import phd_ms

## Necessary parameters
# Change this line to the file with input data
DATA = '/home/pbeamer/Documents/h5ad/graphst/visium_hne_graphst.h5ad'

## Optional parameters (don't change these unless you know what you're doing.)
# Key in adata.obsm of the embedding to cluster
EMBEDDING = 'X_gst'
# Leiden resolutions, and the adata.obs keys to save them under
RESOLUTIONS = np.linspace(start=0.15, stop=.95, num=8)
RES_KEYS = [f'leiden_{r:.3f}' for r in RESOLUTIONS]
# Filtration index ('jaccard' or 'containment')
INDEX = 'containment'


def main(data, embedding, resolutions, res_keys, index):
    adata = phd_ms.tl.preprocess_leiden(data, output_file=data, emb=embedding, resolution=resolutions,
                                        res_keys=res_keys, ground_truth=None)
    print('Preprocessing complete. (1/3)')
    cluster_complex, clusterings = phd_ms.tl.cluster_filtration(adata, res_keys=res_keys, index=index)
    print('Preparing to plot. (2/3)')
    phd_ms.tl.point_click_multiscale(adata.obsm['spatial'], cluster_complex, clusterings)
    print('Done. (3/3)')


if __name__ == '__main__':
    main(DATA, EMBEDDING, RESOLUTIONS, RES_KEYS, INDEX)
