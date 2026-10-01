"""PHD-MS: Persistent Homology for Domains at Multiple Scales.

Submodules
----------
pp           preprocessing (multi-resolution Leiden clustering)
tl           cluster graph and multiscale domains on AnnData
pl           plotting
bm           benchmarks against a ground truth
core         the underlying algorithms (NumPy only)
interactive  point-and-click exploration
"""
from importlib.metadata import PackageNotFoundError, version as _version

from . import core, pp, tl, pl, bm, interactive
from .core import ClusterGraph, MergeTree, MultiscaleDomains

try:
    __version__ = _version('phd_ms')
except PackageNotFoundError:  # running from a source checkout
    __version__ = 'unknown'

__all__ = ['core', 'pp', 'tl', 'pl', 'bm', 'interactive', 'ClusterGraph', 'MergeTree', 'MultiscaleDomains']
