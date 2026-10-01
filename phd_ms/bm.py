"""Benchmarks: compare multiscale (or single-scale) domains with a ground truth."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tqdm import trange


def clusters_to_distribution(clusters):
    """Convert a clustering into per-domain spatial distributions.

    Parameters
    ----------
    clusters : pd.Series (categorical) or np.ndarray of shape (n_spots, n_domains)
        Either hard cluster labels (NaN labels are ignored) or a matrix of
        domain scores (e.g. coreness). Scores below 0.01 are treated as 0.

    Returns
    -------
    distribution : np.ndarray, shape (n_domains, n_spots)
        Each row is a probability distribution over spots.
    cmat : np.ndarray, shape (n_spots, n_domains)
        Domain membership/score matrix.
    """
    if isinstance(clusters, pd.Series):
        codes = np.asarray(clusters.cat.codes)
        n_domains = len(clusters.cat.categories)
        distribution = np.zeros((n_domains, len(clusters)))
        labelled = codes >= 0
        distribution[codes[labelled], np.flatnonzero(labelled)] = 1
        cmat = distribution.T.copy()
    elif isinstance(clusters, np.ndarray):
        cmat = clusters.copy()
        distribution = np.where(clusters < 0.01, 0, clusters).T.astype(float)
    else:
        raise TypeError('clusters must be a categorical pandas Series or a numpy array')

    distribution /= np.sum(distribution, axis=1, keepdims=True)
    return distribution, cmat


def mutual_information(mat1, mat2):
    """Mutual information and NMI between two soft clusterings.

    Rows are spots, columns are domains. Rows with nonzero total mass are
    normalized to sum to one.
    """
    d1 = mat1.copy()
    d2 = mat2.copy()
    for d in (d1, d2):
        nonzero = np.sum(d, axis=1) != 0
        d[nonzero, :] /= np.sum(d[nonzero, :], axis=1, keepdims=True)

    m = d1.shape[0]
    if m != d2.shape[0]:
        raise ValueError(f'Distributions must have the same number of rows ({m} vs {d2.shape[0]})')

    joint = d1.T @ d2                       # inner products, shape (n1, n2)
    marg = np.outer(np.sum(d1, axis=0), np.sum(d2, axis=0))
    mutual_info = np.sum(1 / m * joint * np.log(m * joint / marg + 1e-16))
    nmi = mutual_info / (0.5 * (entropy(d1) + entropy(d2)))
    return mutual_info, nmi


def entropy(d):
    """Entropy of the column masses of a (spots x domains) soft clustering."""
    p = np.sum(d, axis=0) / d.shape[0]
    return -np.sum(p * np.log(p + 1e-16))


def wasserstein_metric(ground_truth_distributions, multiscale_distributions, dmat):
    """For each ground-truth domain, find the closest multiscale domain in W1.

    Returns
    -------
    costs : list of float
        Wasserstein distance (in the units of ``dmat``) to the best match.
    matches : list of int
        Index of the best-matching multiscale domain.
    """
    import ot

    scale = np.max(dmat)
    M = dmat / scale
    n_g = ground_truth_distributions.shape[0]
    n_m = multiscale_distributions.shape[0]
    g_cost = np.zeros((n_g, n_m))
    for k in trange(n_g * n_m, desc='Wasserstein distances'):
        i1, i2 = divmod(k, n_m)
        g_cost[i1, i2] = ot.emd2(ground_truth_distributions[i1, :], multiscale_distributions[i2, :], M)

    costs = list(np.min(g_cost, axis=1) * scale)
    matches = list(np.argmin(g_cost, axis=1))
    return costs, matches


def nmi_metric(gmat, mmat, its):
    """Choose a subset of multiscale domains maximizing NMI with the ground truth.

    Starts from the Hungarian matching on a Jaccard-like overlap, then runs a
    randomized search for ``its`` iterations (uses ``np.random``; seed it for
    reproducibility).

    Returns
    -------
    mi, nmi : float
    nmi_feats : list of int
        Selected columns of ``mmat``.
    """
    # Keep spots covered by both clusterings, and domains with nonzero mass.
    rows = (np.sum(gmat, axis=1) != 0) & (np.sum(mmat, axis=1) != 0)
    d1 = gmat[rows, :]
    d2 = mmat[rows, :]
    d1 = d1[:, np.sum(d1, axis=0) != 0]
    d2_cols = np.flatnonzero(np.sum(d2, axis=0) != 0)  # map back to mmat columns at the end
    d2 = d2[:, d2_cols]

    inner = d1.T @ d2
    sq1 = np.linalg.norm(d1, axis=0)[:, None] ** 2
    sq2 = np.linalg.norm(d2, axis=0)[None, :] ** 2
    overlap = inner / (sq1 + sq2 - inner + 1e-16)

    def hungarian_order(feats):
        a, b = linear_sum_assignment(overlap[:, feats], maximize=True)
        return [feats[j] for _, j in sorted(zip(a, b))]

    def coverage(feats):
        return 1 - np.sum(np.all(d2[:, feats] == 0, axis=1)) / d2.shape[0]

    nmi_feats = [int(j) for _, j in sorted(zip(*linear_sum_assignment(overlap, maximize=True)))]
    _, nmi = mutual_information(d1, d2[:, nmi_feats])
    best = [(nmi, nmi_feats, coverage(nmi_feats))]
    min_norm = np.min(np.linalg.norm(d2, axis=0))
    ms_domains = set(range(d2.shape[1]))

    for i in trange(its, desc='Optimizing NMI'):
        n = np.random.choice([0, 1, 2, 3])
        if i % 1000 < 500:
            # Exploration: restart from a random subset.
            if i % 1000 == 0:
                best.append(best[np.random.choice(list(range(len(best))))])
            nmi_feats = list(np.random.choice(list(ms_domains),
                                              size=min([len(ms_domains), d1.shape[1] + n]),
                                              replace=False))
        else:
            # Exploitation: swap a few domains of the current best.
            m = np.random.choice([0, 1, 2, 3])
            if 3 >= len(best[-1][1]):
                m = np.random.choice(list(range(len(best[-1][1]))))
            nmi_feats = list(np.random.choice(best[-1][1], size=len(best[-1][1]) - m, replace=False))
            pool = list(ms_domains - set(nmi_feats))
            nmi_feats.extend(np.random.choice(pool, size=min([len(pool), m + n]), replace=False))

        matched = hungarian_order(nmi_feats)
        nmi_feats = matched + list(set(nmi_feats) - set(matched))

        # Drop domains that add little beyond those ahead of them.
        matches = d2[:, nmi_feats].copy()
        matches[:, 1:] -= np.cumsum(matches, axis=1)[:, :-1]
        matches[matches < 0] = 0
        keep = np.linalg.norm(matches, axis=0) >= min_norm
        nmi_feats = [f for f, k in zip(nmi_feats, keep) if k]

        _, nmi = mutual_information(d1, d2[:, nmi_feats])
        if nmi > best[-1][0]:
            best[-1] = (nmi, nmi_feats, coverage(nmi_feats))

    nmi_feats = max(best, key=lambda x: x[0])[1]
    mi, nmi = mutual_information(d1, d2[:, nmi_feats])
    return mi, nmi, [int(d2_cols[f]) for f in nmi_feats]


def benchmark(ground_truth, domains, spatial, metrics=('wasserstein', 'nmi'), conversion_factor=1,
              nmi_iterations=50000, plots=False):
    """Compare domains with a ground-truth clustering.

    Parameters
    ----------
    ground_truth : pd.Series (categorical)
    domains : np.ndarray (n_spots, n_domains) of coreness scores, MultiscaleDomains,
        or pd.Series of hard labels
    spatial : np.ndarray, shape (n_spots, 2)
    metrics : iterable of {'wasserstein', 'nmi'}
    conversion_factor : float
        Scale applied to spatial coordinates, to report distances in physical units.
    nmi_iterations : int
        Iterations of the randomized NMI search (uses ``np.random``; seed it for
        reproducibility).
    plots : bool
        Plot matched ground-truth and multiscale domains.

    Returns
    -------
    dict with keys 'wasserstein costs', 'wasserstein matches', 'nmi', 'nmi matches', 'mi'
    (for the metrics requested).
    """
    from .core import MultiscaleDomains
    if isinstance(domains, MultiscaleDomains):
        domains = domains.coreness
    for metric in metrics:
        if metric not in ('wasserstein', 'nmi'):
            raise ValueError(f'Unknown metric {metric!r}')

    gt_dist, gmat = clusters_to_distribution(ground_truth)
    ms_dist, mmat = clusters_to_distribution(domains)
    spatial = np.asarray(spatial)
    output = {}
    for metric in metrics:
        if metric == 'wasserstein':
            import ot
            dmat = ot.dist(spatial * conversion_factor, spatial * conversion_factor, metric='euclidean')
            costs, matches = wasserstein_metric(gt_dist, ms_dist, dmat)
            output['wasserstein costs'] = costs
            output['wasserstein matches'] = matches
            if plots:
                from . import pl
                for j, m in enumerate(matches):
                    pl.domain(gmat[:, j], spatial, title=f'Ground truth domain {j}')
                    pl.domain(mmat[:, m], spatial, title=f'Best Wasserstein match {j}')
        else:
            mi, nmi, feats = nmi_metric(gmat, mmat, nmi_iterations)
            output['nmi'], output['nmi matches'], output['mi'] = nmi, feats, mi
            if plots:
                from . import pl
                for j, f in enumerate(feats):
                    pl.domain(mmat[:, f], spatial, title=f'NMI domain {j}')
    return output
