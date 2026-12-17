"""Two composite manuscript figures built from pipeline tables.

  fig_weights_lambda.(pdf|png)  stacking weights and kriging weight per outer fold, three settings
  fig_latitude_bands.(pdf|png)  RMSE by 5-degree latitude band, three settings

Usage: python make_new_figures.py <results_dir> <out_dir>
Colours follow the pipeline palette (proposed model blue, best baseline orange, others grey).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
A = RES / "analysis"

CAT = ["#257de0", "#f47230", "#00b894"]  # fixed categorical order: setting 1, 2, 3
ACCENT, BEST, GREY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "legend.frameon": False,
})
SETTINGS = [("float_group", "S100", "S$_{100}$, float-grouped"),
            ("float_group", "S1050", "S$_{10–50}$, float-grouped"),
            ("spatial_block", "S100", "S$_{100}$, spatial-block")]


def panel_label(ax, s):
    ax.text(-0.08, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- figure: weights and lambda
W = {s[:2]: pd.read_csv(A / s[0] / s[1] / "tables/stacking_weights_lambda_per_fold.csv") for s in SETTINGS}
bases = ["DAPT", "SVR", "CatBoost", "MLP", "CNN1D"]
blabel = {"CNN1D": "1D-CNN"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.48, 3.1), gridspec_kw={"width_ratios": [2.6, 1]})
width = 0.24
for k, s in enumerate(SETTINGS):
    d = W[s[:2]]
    pos = np.arange(len(bases)) + (k - 1) * (width + 0.03)
    bp = ax1.boxplot([d[f"w_{b}"].values for b in bases], positions=pos, widths=width, patch_artist=True,
                     showfliers=True, medianprops={"color": "white", "lw": 1.2},
                     whiskerprops={"color": CAT[k], "lw": 1}, capprops={"color": CAT[k], "lw": 1},
                     flierprops={"marker": "o", "ms": 2.5, "mfc": CAT[k], "mec": "white", "mew": 0.4},
                     boxprops={"lw": 0})
    for p in bp["boxes"]:
        p.set_facecolor(CAT[k])
    ax1.plot([], [], "s", color=CAT[k], ms=6, label=s[2])
ax1.axhline(0.2, color=TEXT2, lw=0.8, ls=(0, (1, 2)), label="Equal weight $1/M$")
ax1.axhline(0.1, color=TEXT2, lw=0.8, ls=(0, (3, 2)), label="Minimum weight $\\gamma/M$")
ax1.set_xticks(range(len(bases)))
ax1.set_xticklabels([blabel.get(b, b) for b in bases])
ax1.set_ylabel("Super-learner weight $w_j$")
ax1.set_ylim(0.05, 0.56)
ax1.set_xlim(-0.55, 4.55)
ax1.legend(loc="lower left", fontsize=6.8, ncol=3, bbox_to_anchor=(0.0, 1.01, 1.0, 0.2), mode="expand", handlelength=1.8)
ax1.text(-0.08, 1.17, "(a)", transform=ax1.transAxes, fontsize=10, fontweight="bold", va="bottom")

rng = np.random.RandomState(0)
for k, s in enumerate(SETTINGS):
    lam = W[s[:2]]["rk_lambda"].values
    x = k + rng.uniform(-0.17, 0.17, len(lam))
    ax2.scatter(x, lam, s=14, color=CAT[k], edgecolor="white", linewidth=0.5, zorder=3)
    ax2.plot([k - 0.26, k + 0.26], [np.median(lam)] * 2, color=TEXT, lw=1.4, zorder=4)
    ax2.text(k, 1.07, f"{100 * np.mean(lam > 0):.0f}%", ha="center", va="bottom", fontsize=7, color=TEXT)
ax2.text(1.0, 1.19, "folds with $\\lambda^\\ast>0$", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
ax2.set_xticks(range(3))
ax2.set_xticklabels(["S$_{100}$\nfloat", "S$_{10–50}$\nfloat", "S$_{100}$\nblock"])
ax2.set_ylabel("Kriging weight $\\lambda^\\ast$")
ax2.set_ylim(-0.05, 1.28)
ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax2.set_xlim(-0.5, 2.5)
ax2.text(-0.25, 1.17, "(b)", transform=ax2.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.tight_layout(w_pad=2.0)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_weights_lambda.{ext}", dpi=600, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure: latitude bands
df = pd.read_csv(RES / "dataset_used.csv")
edges = [39.999, 45, 50, 55, 60, 65]
counts = pd.cut(df.lat, edges).value_counts().sort_index().values
labels = [f"{a}–{b}°N\nn = {n}" for a, b, n in zip([40, 45, 50, 55, 60], [45, 50, 55, 60, 65], counts)]
best = {("float_group", "S100"): "MLP", ("float_group", "S1050"): "CatBoost", ("spatial_block", "S100"): "SVR"}
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.7), sharey=True)
for ax, s, lab in zip(axes, SETTINGS, ["(a)", "(b)", "(c)"]):
    t = pd.read_csv(A / s[0] / s[1] / "tables/table_rmse_by_latitude_band.csv", index_col=0)
    t.index = [i.replace(" (proposed)", "") for i in t.index]
    prop = [i for i in t.index if i.startswith("PhyStack-RK") and "raw" not in i][0]
    others = t.drop(index=[i for i in t.index if i.startswith("PhyStack")] + [best[s[:2]]])
    x = np.arange(t.shape[1])
    ax.fill_between(x, others.min(0).values, others.max(0).values, color=GREY, alpha=0.25, lw=0,
                    label="Other baselines (range)")
    ax.plot(x, t.loc[best[s[:2]]].values, "-s", color=BEST, lw=1.6, ms=4.5, mec="white", mew=0.6,
            label=f"Best baseline ({best[s[:2]]})")
    ax.plot(x, t.loc[prop].values, "-o", color=ACCENT, lw=2, ms=5, mec="white", mew=0.6, label="PhyStack-RK",
            zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_title(s[2], fontsize=8, color=TEXT)
    panel_label(ax, lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], fontsize=6.3, loc="upper center", handlelength=1.6)
axes[0].set_ylabel("RMSE (PSS-78)")
axes[0].set_ylim(0.02, 0.24)
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_latitude_bands.{ext}", dpi=600, bbox_inches="tight")
plt.close(fig)
print("band counts", counts.tolist())
