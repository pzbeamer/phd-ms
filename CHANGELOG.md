# Changelog

## 2.0.0

### New API

The package is organized like scanpy:

- `phd_ms.pp`: preprocessing (`leiden`, `reflect`)
- `phd_ms.tl`: `cluster_graph`, `multiscale`, `assign_domains`, `heterogeneity`
- `phd_ms.pl`: `domain`, `domains`, `heterogeneity`, `clusterings`, `persistence_diagram`, `barcode`
- `phd_ms.bm`: `benchmark` and the underlying metrics
- `phd_ms.interactive`: `point_click`
- `phd_ms.core`: the algorithms on plain arrays: `ClusterGraph`, `merge_tree` / `MergeTree`, `compute_domains` / `MultiscaleDomains`

`tl.multiscale` stores coreness in `adata.obsm['multiscale']` and per-domain
birth, death, persistence and founding cluster in `adata.uns['multiscale']`.

### Migrating from 1.x

| 1.x (deprecated, still works) | 2.0 |
|---|---|
| `tl.preprocess_leiden(file, emb=..., resolution=..., neighbors=...)` | `adata = sc.read_h5ad(file)`; `keys = pp.leiden(adata, resolutions=..., use_rep=..., n_neighbors=...)` |
| `tl.cluster_filtration(adata, res_keys, index)` | `tl.cluster_graph(adata, res_keys, index)` (`.to_simplex_tree()` for gudhi) |
| `tl.map_multiscale(spatial, complex, clusters, num_domains, filt, order=...)` | `tl.multiscale(adata, res_keys, num_domains=..., min_persistence=filt, order=...)` |
| `tl.point_click_multiscale(...)` | `interactive.point_click(adata)` |
| `tl.ground_truth_benchmark(...)` | `bm.benchmark(...)` |
| `tl.construct_clustering(adata, domains)` | `tl.assign_domains(adata, domains)` |
| `tl.plot_multiscale`, `tl.plot_singlescale` | `pl.domain`, `pl.clusterings` |

### Changed results

- **Coreness** is now computed from the full merge tree: the fraction of a
  domain's lifetime during which a spot belongs to it. Compared with 1.x:
  - Spots in the founding cluster always have coreness 1. (1.x could give them
    the domain's lowest score.)
  - Scores are scaled by the domain's own lifetime. 1.x min-max normalized
    against a fixed "outside" value of 1.001, which pushed every spot in a
    short-lived domain close to 1.
  - A domain's coreness no longer depends on `min_persistence` (`filt`). In 1.x,
    filtering out domains also changed the scores of the domains that remained.
  - Heterogeneity is `coreness @ persistence`, without the `- 1` offset.
- The cluster graph and persistence diagram are unchanged from 1.3 (pinned by
  `tests/test_regression.py`).
- `bm.nmi_metric` now returns column indices into the matrix passed in. 1.x
  returned indices into an internally filtered matrix.

### Other

- `pp.leiden(flavor='igraph')` for the much faster igraph backend (default stays
  `'leidenalg'`, so clusterings match 1.x).
- Test suite (`pytest`), including a brute-force check of coreness and a
  comparison with gudhi's persistence; GitHub Actions CI on Python 3.9–3.13.
- Packaging moved to `pyproject.toml`; scikit-learn is no longer a dependency.

## 1.3

Bug fixes and a ~10^4x faster cluster filtration; outputs match 1.2 apart from
tie-breaking between equal-weight edges.
