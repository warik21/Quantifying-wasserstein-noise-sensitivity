"""Shared matplotlib rcParams for camera-ready paper figures.

Usage:
    import matplotlib.pyplot as plt
    from utils.paper_style import PAPER_RCPARAMS
    plt.rcParams.update(PAPER_RCPARAMS)

Or scoped to a single figure:
    import matplotlib as mpl
    from utils.paper_style import PAPER_RCPARAMS
    with mpl.rc_context(rc=PAPER_RCPARAMS):
        fig, ax = plt.subplots()
        ...

Requires a working LaTeX install (text.usetex=True). If LaTeX is unavailable,
swap text.usetex to False — the rest of the styling still applies.
"""

PAPER_RCPARAMS = {
    "font.family": "serif",
    "text.usetex": True,
    "axes.labelsize": 14,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.0,
    "legend.fancybox": True,
    "legend.framealpha": 0.8,
    "grid.color": "#C0C0C0",
}
