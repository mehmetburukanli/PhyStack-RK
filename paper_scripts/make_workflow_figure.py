"""Draw the PhyStack-RK workflow schematic (Figure 2 of the manuscript).

Usage: python make_workflow_figure.py <output_dir>
Writes Figure_2.pdf (vector) and Figure_2.png (600 dpi).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ACCENT, ACCENT_LIGHT = "#257de0", "#e6f0fc"
GREY_EDGE, GREY_FILL, TEXT = "#6b6b6b", "#f3f3f3", "#1a1a1a"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, body="", accent=False, dark=False, title_size=7.4, body_size=6.3):
    fc = ACCENT if dark else (ACCENT_LIGHT if accent else GREY_FILL)
    ec = ACCENT if (accent or dark) else GREY_EDGE
    tc = "white" if dark else TEXT
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 0.018, title, ha="center", va="top", fontsize=title_size,
                fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.052, body, ha="center", va="top", fontsize=body_size, color=tc,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=tc)


def arrow(ax, x0, y0, x1, y1, color=GREY_EDGE, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.48, 4.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=GREY_EDGE, lw=0.9, solid_capstyle="round")

    # ---------------------------------------------------------------- inputs and features
    box(ax, 0.012, 0.61, 0.150, 0.26, "Argo profile",
        "in situ temperature\nT(p), p = 10–200 dbar\n(39 levels, 5 dbar)\n\nlatitude, longitude,\nday of year")
    box(ax, 0.185, 0.50, 0.170, 0.44, "Input construction",
        "39 raw temperatures\n\n24 physics descriptors:\nLegendre scores,\ngradients, thermocline,\ninversions, mixed-layer\ndepth, stratification,\nheat content\n\n6 space-time terms\n\nsequence: [T, ∂T/∂p]")
    arrow(ax, 0.164, 0.74, 0.183, 0.74)

    # ---------------------------------------------------------------- base learners
    bx, bw = 0.385, 0.205
    ax.text(bx + bw / 2, 0.965, "Base learners", ha="center", va="center", fontsize=7.4, fontweight="bold")
    box(ax, bx, 0.725, bw, 0.215, "DAPT (2-member ensemble)",
        "depth tokens + depth embedding\n2-layer Transformer encoder\nattention pooling over depth\nFourier space-time encoding\nGaussian head (mean, variance)",
        dark=True, title_size=6.8, body_size=6.0)
    ys = [0.645, 0.580, 0.515, 0.450]
    names = ["SVR (RBF kernel)", "CatBoost", "MLP", "1D-CNN"]
    for yy, nm in zip(ys, names):
        box(ax, bx, yy, bw, 0.052, nm, title_size=6.6)
    centres = [0.8325] + [y + 0.026 for y in ys]
    xd = 0.370  # distributor
    line(0.357, 0.74, xd, 0.74)
    line(xd, min(centres), xd, max(centres))
    for yy in centres:
        arrow(ax, xd, yy, bx - 0.004, yy)
    xc = 0.604  # collector
    for yy in centres:
        line(bx + bw + 0.004, yy, xc, yy)
    line(xc, min(centres), xc, max(centres))

    # ---------------------------------------------------------------- stacking chain
    sx, sw = 0.620, 0.218
    box(ax, sx, 0.765, sw, 0.175, "Shrunk NNLS super-learner",
        "inner grouped CV (V = 5)\nout-of-fold matrix O\nw = (1−γ) ŵ/Σŵ + γ/M,  ŵ ≥ 0\nconvex weights, γ = 0.5", accent=True,
        title_size=6.9, body_size=6.0)
    box(ax, sx, 0.565, sw, 0.175, "Adaptive residual kriging",
        "GP on OOF residuals r\nMatérn-3/2 in (x km, y km, t days)\n+ nugget; correction λ·r̂(s)\nλ ∈ [0, 1] by leave-fold-out", accent=True,
        title_size=6.9, body_size=6.0)
    box(ax, sx, 0.365, sw, 0.175, "Conformal calibration",
        "cross-fitted residuals e\nu² = σ̄²(DAPT) + σ̃²\nq = conformal quantile of |e|/u\ninterval: Ŝ ± q·u", accent=True,
        title_size=6.9, body_size=6.0)
    arrow(ax, xc, 0.80, sx - 0.004, 0.80)
    arrow(ax, sx + sw / 2, 0.765, sx + sw / 2, 0.743)
    arrow(ax, sx + sw / 2, 0.565, sx + sw / 2, 0.543)

    # ---------------------------------------------------------------- output
    box(ax, 0.862, 0.50, 0.126, 0.30, "Output",
        "salinity at 100 dbar\nor mean over\n10–50 dbar\n\n95% prediction\ninterval\n\nbase weights,\nλ, attention")
    arrow(ax, sx + sw + 0.004, 0.652, 0.860, 0.652)
    arrow(ax, sx + sw + 0.004, 0.452, 0.860, 0.54, rad=0.2)

    # ---------------------------------------------------------------- evaluation protocol band
    ax.add_patch(FancyBboxPatch((0.012, 0.018), 0.976, 0.262, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc="white", ec=GREY_EDGE, lw=0.8, ls=(0, (3, 2))))
    ax.text(0.03, 0.253, "Evaluation protocol (common to all 12 models)", ha="left", va="center",
            fontsize=7.4, fontweight="bold")
    cols = [
        ("Nested cross-validation",
         "outer: 5 folds; float-grouped,\n5 seeds (main), and 5° spatial\nblocks, 3 seeds (sensitivity)\ninner: grouped folds only"),
        ("Tuning and fitting",
         "Optuna TPE + median pruning\npreprocessing fitted on\ntraining folds; grouped\nearly stopping for networks"),
        ("Statistics",
         "Friedman / Iman–Davenport,\nNemenyi, Wilcoxon–Holm,\ncorrected resampled t-test,\nCliff's δ, float bootstrap"),
        ("Diagnostics",
         "PICP, MPIW, interval score,\nCRPS, Moran's I of residuals,\nablations, SHAP, cost"),
        ("Reproducibility",
         "810 resumable units,\none atomic JSON per unit,\nfixed seeds, logged\nenvironment and config"),
    ]
    cw = 0.183
    for i, (t, b) in enumerate(cols):
        box(ax, 0.028 + i * (cw + 0.008), 0.036, cw, 0.180, t, b, title_size=6.8, body_size=5.9)

    fig.savefig(out / "Figure_2.pdf")
    fig.savefig(out / "Figure_2.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
