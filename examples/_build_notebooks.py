"""Generate the v2 example notebooks (run from the repo root: python examples/_build_notebooks.py)."""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

INTRO = """\
**Pipeline.** PHD-MS clusters the tissue at several Leiden resolutions and links
each cluster to the overlapping clusters at the next coarser resolution, giving a
*cluster graph* whose edges are weighted by `1 - overlap`. Sweeping a threshold
over these weights and tracking connected components (0-dimensional persistent
homology) gives the multiscale domains. Each domain has a **persistence** (how
long it stays separate from older domains) and a per-spot **coreness**, the
fraction of the domain's lifetime during which the spot belongs to it."""

IMPORTS = """\
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import phd_ms

print('phd_ms', phd_ms.__version__)"""

SUMMARY = """\
# Summary of the most persistent domains
pd.DataFrame({
    'persistence': adata.uns['multiscale']['persistence'],
    'death': adata.uns['multiscale']['death'],
    'founding clustering': adata.uns['multiscale']['root_key'],
    'founding cluster': adata.uns['multiscale']['root_label'],
    'spots with coreness > 0.5': (adata.obsm['multiscale'] > 0.5).sum(axis=0),
}).head(NUM_DOMAINS)"""

DIAGRAM = """\
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
phd_ms.pl.persistence_diagram(domains, annotate=NUM_DOMAINS, ax=axes[0])
phd_ms.pl.barcode(domains, ax=axes[1])
axes[0].set_title('Persistence diagram')
axes[1].set_title('Barcode')
plt.show()"""

DIAGRAM_MD = """\
## Persistence

All clusters are born at 0, so every point sits on the vertical axis; its height
(death) is the domain's persistence. The top point is the whole tissue, which
never dies and is drawn at 1. Numbers label domains in order of persistence,
matching the columns of `adata.obsm['multiscale']`."""

DOMAINS_MD = """\
## Multiscale domains

Coreness is shown on a logit colour scale: red spots are the core of the domain,
blue spots are outside it. The heterogeneity map sums coreness weighted by
persistence; high values mark spots that belong robustly to many nested domains."""

DOMAINS = """\
phd_ms.pl.domains(adata, indices=range(NUM_DOMAINS))
phd_ms.pl.heterogeneity(adata)
plt.show()"""


def mouse_brain():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md('# PHD-MS: multiscale domains in the mouse brain\n\n' + INTRO),
        code(IMPORTS),
        md('## Parameters\n\nThe input `.h5ad` should contain spatial coordinates in '
           "`adata.obsm['spatial']` and a spatially aware embedding (here from GraphST)."),
        code("""\
# Change this line to the file with your input data
INPUT_FILE = '/home/pbeamer/Documents/h5ad/graphst/visium_hne_graphst.h5ad'

EMBEDDING = 'X_gst'                               # key in adata.obsm used for clustering
RESOLUTIONS = np.linspace(start=0.15, stop=.95, num=8)
INDEX = 'jaccard'                                 # cluster overlap: 'jaccard' or 'containment'
NUM_DOMAINS = 10                                  # how many domains to plot"""),
        md('## Multi-resolution clustering\n\n`pp.leiden` stores one clustering per resolution in '
           '`adata.obs` and returns their keys from coarse to fine.'),
        code("""\
adata = sc.read_h5ad(INPUT_FILE)
keys = phd_ms.pp.leiden(adata, resolutions=RESOLUTIONS, use_rep=EMBEDDING, n_neighbors=5)
phd_ms.pp.reflect(adata, axes=['y'])   # flip y so the section is upright
phd_ms.pl.clusterings(adata, keys)
plt.show()"""),
        md('## Multiscale domains\n\n`tl.multiscale` builds the cluster graph, computes persistence '
           "and stores the coreness of every domain in `adata.obsm['multiscale']` "
           "(spots x domains, most persistent first), with per-domain information in "
           "`adata.uns['multiscale']`."),
        code('domains = phd_ms.tl.multiscale(adata, keys, index=INDEX)\n'
             "print(f'{domains.n_domains} domains')"),
        code(SUMMARY),
        md(DIAGRAM_MD),
        code(DIAGRAM),
        md(DOMAINS_MD),
        code(DOMAINS),
        md('## From domains to a hard clustering\n\nPick a few domains (columns) and assign each '
           'spot to the one in which it is most core.'),
        code("""\
adata.obs['phd_ms'] = phd_ms.tl.assign_domains(adata, domains=[1, 2, 3, 4])
phd_ms.pl.clusterings(adata, ['phd_ms'])
plt.show()"""),
        md('## Explore interactively\n\nIn a local session with an interactive matplotlib backend '
           'you can click a spot to see every domain containing it:\n\n'
           '```python\n%matplotlib qt\nphd_ms.interactive.point_click(adata)\n```'),
        md('## Save'),
        code("# adata.write_h5ad(INPUT_FILE.replace('.h5ad', '_phd_ms.h5ad'))"),
    ]
    return nb


def visium_benchmark():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md('# PHD-MS: benchmark on Visium DLPFC\n\n' + INTRO + '\n\n'
           'Here we compare the multiscale domains with manually annotated cortical layers, '
           'and with the single-resolution clustering closest to the annotation.'),
        code(IMPORTS),
        md('## Parameters'),
        code("""\
# Change this line to the file with your input data
INPUT_FILE = '/home/pbeamer/Documents/h5ad/graphst/adata_151673_gst_0.h5ad'

EMBEDDING = 'X_gst'          # key in adata.obsm used for clustering
GROUND_TRUTH = 'cluster'     # key in adata.obs with the annotated layers
RESOLUTIONS = np.linspace(start=0.15, stop=.95, num=8)
INDEX = 'containment'
NUM_DOMAINS = 10
MICRONS_PER_UNIT = 16.435    # converts spatial coordinates to microns for the Wasserstein distance
NMI_ITERATIONS = 5000        # randomized search; increase for a more thorough optimum"""),
        md('## Multi-resolution clustering'),
        code("""\
adata = sc.read_h5ad(INPUT_FILE)
keys = phd_ms.pp.leiden(adata, resolutions=RESOLUTIONS, use_rep=EMBEDDING, n_neighbors=5)
phd_ms.pl.clusterings(adata, [GROUND_TRUTH] + keys)
plt.show()"""),
        md('## Multiscale domains'),
        code('domains = phd_ms.tl.multiscale(adata, keys, index=INDEX)\n'
             "print(f'{domains.n_domains} domains')"),
        code(SUMMARY),
        md(DIAGRAM_MD),
        code(DIAGRAM),
        md(DOMAINS_MD),
        code(DOMAINS),
        md('## Benchmark against the annotation\n\n'
           '* **Wasserstein**: for each annotated layer, the earth mover\'s distance (in microns) '
           'to the closest multiscale domain.\n'
           '* **NMI**: a randomized search for the set of domains with the highest normalized '
           'mutual information with the annotation.'),
        code("""\
np.random.seed(0)
ms = phd_ms.bm.benchmark(adata.obs[GROUND_TRUTH], domains, adata.obsm['spatial'],
                         conversion_factor=MICRONS_PER_UNIT, nmi_iterations=NMI_ITERATIONS, plots=True)
plt.show()
print(f"NMI: {ms['nmi']:.3f} using domains {ms['nmi matches']}")"""),
        md('## Comparison with a single resolution\n\nWe take the Leiden clustering whose number of '
           'clusters is closest to the number of annotated layers.'),
        code("""\
n_truth = len(adata.obs[GROUND_TRUTH].cat.categories)
single_key = min(keys, key=lambda k: abs(len(adata.obs[k].cat.categories) - n_truth))
print(f'{single_key}: {len(adata.obs[single_key].cat.categories)} clusters vs {n_truth} layers')

np.random.seed(0)
ss = phd_ms.bm.benchmark(adata.obs[GROUND_TRUTH], adata.obs[single_key], adata.obsm['spatial'],
                         conversion_factor=MICRONS_PER_UNIT, nmi_iterations=NMI_ITERATIONS)"""),
        code("""\
layers = adata.obs[GROUND_TRUTH].cat.categories
table = pd.DataFrame({'multiscale': ms['wasserstein costs'], single_key: ss['wasserstein costs']},
                     index=pd.Index(layers, name='layer'))
table.loc['mean'] = table.mean()
print(f"NMI  multiscale {ms['nmi']:.3f}  |  {single_key} {ss['nmi']:.3f}")
table.round(1)"""),
    ]
    return nb


if __name__ == '__main__':
    for name, build in [('mouse_brain_v2', mouse_brain), ('visium_benchmark_v2', visium_benchmark)]:
        nb = build()
        nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
        nbf.write(nb, os.path.join(HERE, f'{name}.ipynb'))
        print('wrote', name)
