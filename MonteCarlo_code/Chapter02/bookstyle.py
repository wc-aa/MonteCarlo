"""Common figure style for the book (white background, sans-serif, book colors)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2563eb"
RED = "#dc2626"
GREY = "#64748b"

def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#0f172a",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": False,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "dejavusans",
    })
