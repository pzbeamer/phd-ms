"""PHD-MS: Persistent Homology for Domains at Multiple Scales."""
import sys

from . import tools as tl

# Allow ``import phd_ms.tl`` as well as ``phd_ms.tl``.
sys.modules[f'{__name__}.tl'] = tl
