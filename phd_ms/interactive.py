"""Point-and-click exploration of multiscale domains (requires ``mpl_point_clicker``)."""
import numpy as np
import matplotlib.pyplot as plt

from . import pl


def point_click(data, spatial=None, threshold=0.95, key='multiscale', spatial_key='spatial'):
    """Click a spot to see every domain in which its coreness exceeds ``threshold``.

    Click a spot, close the window, and the matching domains are plotted.
    Repeat until 'E' is entered at the prompt.

    Parameters
    ----------
    data : MultiscaleDomains, coreness matrix, or AnnData processed by :func:`phd_ms.tl.multiscale`
    spatial : np.ndarray, shape (n_spots, 2), optional (required unless ``data`` is AnnData)
    threshold : float

    Returns
    -------
    list of int
        Indices of every domain that was shown.
    """
    try:
        from mpl_point_clicker import clicker
    except ImportError as e:
        raise ImportError('point_click requires mpl_point_clicker: pip install "phd_ms[interactive]"') from e

    coreness, spatial = pl._coreness_and_spatial(data, spatial, key, spatial_key)
    shown = []
    while True:
        with plt.rc_context({'font.size': 25}):
            fig, ax = plt.subplots(figsize=(15, 15))
            ax.scatter(spatial[:, 0], spatial[:, 1], c='k', s=100)
            ax.set_title('Click once to specify spot. Close to visualize domains')
            ax.xaxis.set_ticklabels([])
            ax.yaxis.set_ticklabels([])
            klicker = clicker(ax, ['spot'], markers=['*'], markersize=30, colors=['red'])
            fig.tight_layout()
            plt.show()
        xy = klicker.get_positions()['spot']

        if len(xy) == 0:
            print('No spot selected.')
        else:
            spot = int(np.argmin((spatial[:, 0] - xy[-1][0]) ** 2 + (spatial[:, 1] - xy[-1][1]) ** 2))
            for i in np.flatnonzero(coreness[spot] > threshold):
                shown.append(int(i))
                pl.domain(coreness[:, i], spatial, title=f'Domain {i}', marker=xy[-1])
            plt.show()

        if input('Press E to exit, or Enter to pick another spot: ').strip().upper() == 'E':
            return shown
