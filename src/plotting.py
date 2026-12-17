"""Shared publication style (journal-ready, colour-vision-deficiency aware)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# categorical slots in fixed order (validated CVD-safe order; never cycled)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACCENT = "#257de0"  # proposed model
BASE_GREY = "#9a9a9a"  # baselines
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#8f1d1e"])


def set_style(dpi=600):
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": dpi, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 4, "axes.prop_cycle": matplotlib.cycler(color=CAT),
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def savefig(fig, path_no_ext, formats=("png", "pdf")):
    p = Path(path_no_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(f"{p}.{f}")
    plt.close(fig)


def panel_label(ax, s):
    ax.text(-0.12, 1.04, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def model_colors(models, proposed):
    return {m: (ACCENT if m == proposed else BASE_GREY) for m in models}
