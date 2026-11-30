"""Common figure style of the book (the look of the Chapter 6 figures).

Serif text (Times New Roman, or a metric-compatible substitute), STIX mathematics,
the colour-blind-safe Okabe-Ito palette, thick lines, a light grid, and no top or
right frame. Every Toolbox script calls apply() before plotting and save() at the end.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

BLUE, VERMILION, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
PURPLE, SKY, BLACK, GREY = "#CC79A7", "#56B4E9", "#000000", "#7F7F7F"
PALETTE = [BLUE, VERMILION, GREEN, ORANGE, PURPLE, SKY, BLACK]


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.prop_cycle": cycler(color=PALETTE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2.5,
        "lines.markersize": 7,
        "legend.frameon": True,
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.95,
        "legend.fontsize": 11,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save(fig, name, folder="figures"):
    """Save the figure as PNG (300 dpi) and SVG in ./figures and report the file name."""
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"))
    plt.close(fig)
    print(f"Figure saved: {folder}/{name}.png")
