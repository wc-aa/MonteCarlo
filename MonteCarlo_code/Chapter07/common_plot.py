"""Shared plotting defaults for the Chapter 7 Toolboxes and Reference Laboratories."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    # book typography (as in Chapters 6 and 8): serif text (Times New Roman or a
    # metric-compatible substitute), STIX mathematics, bold panel titles
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.titleweight": "bold",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300,
})

def save(fig, name):
    """Save a figure as PNG and SVG in figures/ and print its relative path."""
    for ext in ("png", "svg"):
        path = os.path.join(FIGDIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
    print(f"Figure saved: {os.path.relpath(os.path.join(FIGDIR, name + '.png'))}")


def log_ticks(ax, ticks, axis="x"):
    """Label a log axis only at the given values, as plain numbers."""
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    a.set_minor_locator(NullLocator())
