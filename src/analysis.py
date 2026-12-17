"""Analysis stage: aggregates every finished unit into tables, statistical tests and figures.

Safe to run at any time (also on partial results); only complete seeds/blocks are used where a
test requires a balanced design.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import PRESSURES, TARGETS
from .metrics import crps_gaussian, interval_metrics, regression_metrics
from .models import BASELINES, MODEL_LABELS, PROPOSED
from .plotting import ACCENT, BASE_GREY, CAT, DIV, SEQ, TEXT, TEXT2, panel_label, plt, savefig, set_style
from .runner import ABLATION_RAW
from .stats_tests import (cluster_bootstrap_delta, friedman_nemenyi, knn_weights, mean_ci, morans_i,
                          pairwise_vs_reference, taylor_stats)
from .utils import read_json
from .eda import geo_ticks

TLAB = {"S100": "S$_{100}$", "S1050": "S$_{10–50}$"}


def _sci(p):
    """Format a p-value as mathtext, e.g. 1.6 x 10^-27."""
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"
LABEL = dict(MODEL_LABELS, **{ABLATION_RAW: "PhyStack-RK (raw features)"})
METRICS = ["RMSE", "MAE", "R2", "KGE", "Bias", "Pearson_r", "d_Willmott", "MedAE", "MaxAE"]
GRID_C = "#bdbdbd"
SCHEME_LABEL = {"float_group": "float-grouped CV", "spatial_block": "spatial-block CV"}


# --------------------------------------------------------------------------- loading
def load_runs(out_dir):
    recs = []
    for p in sorted((Path(out_dir) / "runs").rglob("*.json")):
        try:
            recs.append(read_json(p))
        except Exception:
            continue
    return recs


def tables_from_runs(recs):
    frows, prow = [], []
    for r in recs:
        row = {k: r[k] for k in ("scheme", "target", "seed", "fold", "model", "n_train", "n_test")}
        row.update(r["metrics"])
        row.update({"time_tune_s": r.get("time_tune_s", np.nan), "time_fit_s": r.get("time_fit_s", np.nan),
                    "time_predict_s": r.get("time_predict_s", np.nan)})
        if "interval" in r:
            row.update(dict(r["interval"]))
            row["CRPS"] = r.get("crps", np.nan)
        frows.append(row)
        d = {"scheme": r["scheme"], "target": r["target"], "seed": r["seed"], "fold": r["fold"], "model": r["model"],
             "sample_id": r["sample_id"], "y_true": r["y_true"], "y_pred": r["y_pred"]}
        for k, v in (r.get("extra") or {}).items():
            if isinstance(v, list) and len(v) == len(r["sample_id"]):
                d[k] = v
        prow.append(pd.DataFrame(d))
    fold_df = pd.DataFrame(frows)
    pred_df = pd.concat(prow, ignore_index=True) if prow else pd.DataFrame()
    return fold_df, pred_df


def _complete_seeds(fold_df, n_folds):
    c = fold_df.groupby(["scheme", "target", "model", "seed"]).fold.nunique()
    return c[c == n_folds].reset_index()[["scheme", "target", "model", "seed"]]


def _write(df, path_base, index=True, caption="", label=""):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{path_base}.csv", index=index)
    try:
        df.to_latex(f"{path_base}.tex", index=index, float_format="%.4f", caption=caption or None, label=label or None)
    except Exception:
        pass


def _order(models):
    base = [m for m in BASELINES if m in models]
    return base + [m for m in [PROPOSED, ABLATION_RAW] if m in models]


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# --------------------------------------------------------------------------- figures
def fig_box(fold_df, models, out, title):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    med = fold_df.groupby("model")["RMSE"].median()
    order = [m for m in med.sort_values(ascending=False).index if m in models]
    for ax, met, lab in [(axs[0], "RMSE", "RMSE (PSS-78)"), (axs[1], "R2", "R$^2$")]:
        data = [fold_df.loc[fold_df.model == m, met].values for m in order]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops={"color": TEXT, "linewidth": 1.2})
        for b, m in zip(bp["boxes"], order):
            b.set_facecolor(ACCENT if m == PROPOSED else "#dadada")
            b.set_edgecolor(TEXT2)
        rng = np.random.RandomState(0)
        for i, d in enumerate(data):
            ax.scatter(d, i + 1 + rng.uniform(-0.15, 0.15, len(d)), s=4, color=TEXT2, alpha=0.6, zorder=3)
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([LABEL.get(m, m) for m in order] if met == "RMSE" else [])
        ax.set_xlabel(lab)
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    fig.suptitle(title, fontsize=9)
    savefig(fig, out)


def fig_cd(avg_rank, cd, out, title):
    """Critical difference diagram (Demsar, 2006)."""
    names = list(avg_rank.index)
    r = avg_rank.values
    k = len(r)
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(7.2, 0.25 * half + 1.3))
    ax.set_xlim(-1.6, k + 2.6)
    ax.set_ylim(0.62 - 0.08 * (half - 1) - 0.06, 1.08)
    ax.axis("off")
    ax.hlines(0.85, 1, k, color=TEXT2, lw=1)
    for i in range(1, k + 1):
        ax.vlines(i, 0.83, 0.87, color=TEXT2, lw=1)
        ax.text(i, 0.89, str(i), ha="center", fontsize=8)
    ax.hlines(1.0, 1, 1 + cd, color=TEXT, lw=2)
    ax.text(1 + cd / 2, 1.02, f"CD = {cd:.2f}", ha="center", fontsize=8, va="bottom")
    for i, (n, rv) in enumerate(zip(names, r)):
        left = i < half
        y = 0.62 - 0.08 * (i if left else (k - 1 - i))
        x_text = 0.7 if left else k + 0.3
        col = ACCENT if n == PROPOSED else TEXT
        ax.plot([rv, rv], [0.85, y], color=col, lw=1)
        ax.plot([rv, x_text], [y, y], color=col, lw=1)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{LABEL.get(n, n)} ({rv:.2f})", ha="right" if left else "left",
                va="center", fontsize=7.5, color=col, fontweight="bold" if n == PROPOSED else "normal")
    cl, ybar = [], 0.79
    for i in range(k):
        j = max(jj for jj in range(i, k) if r[jj] - r[i] <= cd)
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for a, b in cl:
        ax.hlines(ybar, r[a] - 0.03, r[b] + 0.03, color=CAT[1], lw=3)
        ybar -= 0.035
    ax.set_title(title, fontsize=8.5)
    savefig(fig, out)


def fig_heat(pmat, out, title):
    labels = [LABEL.get(m, m) for m in pmat.index]
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    v = -np.log10(np.clip(pmat.values.astype(float), 1e-12, 1))
    np.fill_diagonal(v, 0)
    im = ax.imshow(v, cmap=SEQ, vmin=0, vmax=max(3.0, float(np.nanmax(v))))
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j:
                p = pmat.values[i, j]
                ax.text(j, i, "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns", ha="center",
                        va="center", fontsize=6, color="white" if v[i, j] > 2 else TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="−log$_{10}$(Nemenyi p)")
    ax.set_title(title, fontsize=9)
    savefig(fig, out)


def fig_taylor(tstats: pd.DataFrame, out, title):
    sref = tstats["std_ref"].iloc[0]
    fig = plt.figure(figsize=(5.6, 4.4))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    smax = 1.25 * max(tstats["std"].max(), sref)
    ax.set_rlim(0, smax)
    corr_ticks = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0])
    ax.set_thetagrids(np.degrees(np.arccos(corr_ticks)), labels=[str(c) for c in corr_ticks], fontsize=7)
    th = np.linspace(0, np.pi / 2, 200)
    for c in (0.25, 0.5, 0.75):  # centred-RMSD arcs around the reference point
        rr = c * sref
        xs = sref + rr * np.cos(np.linspace(0, np.pi, 200))
        ys = rr * np.sin(np.linspace(0, np.pi, 200))
        ax.plot(np.arctan2(ys, xs), np.hypot(xs, ys), color=GRID_C, lw=0.7, ls="--")
    ax.plot(th, np.full_like(th, sref), color=TEXT2, lw=0.8, ls=":")
    ax.scatter([0], [sref], marker="*", s=90, color=TEXT, zorder=5, label="Observed")
    markers = "osD^v<>pPhX*"
    for i, (m, row) in enumerate(tstats.iterrows()):
        col = ACCENT if m == PROPOSED else BASE_GREY
        ax.scatter(np.arccos(np.clip(row["corr"], -1, 1)), row["std"], s=44 if m == PROPOSED else 24,
                   marker=markers[i % len(markers)], color=col, edgecolor=TEXT, linewidth=0.4, zorder=6,
                   label=LABEL.get(m, m))
    ax.set_xlabel("Standard deviation (PSS-78)", labelpad=18)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=7)
    ax.set_title(title + "\n(angle: correlation; dashed arcs: centred RMSD)", fontsize=8)
    savefig(fig, out)


def fig_obs_pred(seedmean, models, out, title):
    n = len(models)
    fig, axs = plt.subplots(1, n, figsize=(1.85 * n + 0.8, 2.6), constrained_layout=True, sharey=True)
    axs = np.atleast_1d(axs)
    y = seedmean["y_true"].values
    lo, hi = np.percentile(y, 0.2) - 0.15, np.percentile(y, 99.8) + 0.15
    hb = None
    for ax, m, lab in zip(axs, models, "abcdefgh"):
        p = seedmean[m].values
        hb = ax.hexbin(y, p, gridsize=35, cmap=SEQ, mincnt=1, extent=(lo, hi, lo, hi), linewidths=0.1)
        ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
        mt = regression_metrics(y, p)
        ax.text(0.04, 0.96, f"RMSE={mt['RMSE']:.3f}\nR$^2$={mt['R2']:.3f}\nKGE={mt['KGE']:.3f}", transform=ax.transAxes,
                va="top", fontsize=7)
        ax.set_title(LABEL.get(m, m), fontsize=8, color=ACCENT if m == PROPOSED else TEXT)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Observed")
        panel_label(ax, lab)
    axs[0].set_ylabel("Predicted")
    fig.colorbar(hb, ax=axs, shrink=0.8, label="Count")
    fig.suptitle(title, fontsize=9)
    savefig(fig, out)


def fig_resid(seedmean, df_meta, out, title):
    y, p = seedmean["y_true"].values, seedmean[PROPOSED].values
    e = p - y
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    axs[0, 0].hist(e, bins=40, color="#9dc8f7", edgecolor="white", linewidth=0.4, density=True)
    xs = np.linspace(e.min(), e.max(), 300)
    axs[0, 0].plot(xs, stats.norm.pdf(xs, e.mean(), e.std()), color=CAT[1], ls="--", lw=1.5, label="Normal fit")
    axs[0, 0].legend()
    axs[0, 0].set_xlabel("Residual (pred − obs)")
    axs[0, 0].set_ylabel("Density")
    (osm, osr), (sl, ic, _) = stats.probplot(e, dist="norm")
    axs[0, 1].scatter(osm, osr, s=5, color=ACCENT)
    axs[0, 1].plot(osm, sl * osm + ic, color=CAT[1], lw=1.5)
    axs[0, 1].set_xlabel("Theoretical quantiles")
    axs[0, 1].set_ylabel("Residual quantiles")
    axs[1, 0].scatter(p, e, s=5, color=ACCENT, alpha=0.6)
    axs[1, 0].axhline(0, color=TEXT2, lw=1)
    axs[1, 0].set_xlabel("Predicted")
    axs[1, 0].set_ylabel("Residual")
    lat = df_meta.loc[seedmean.index, "lat"].values
    axs[1, 1].scatter(lat, e, s=5, color=ACCENT, alpha=0.6)
    axs[1, 1].axhline(0, color=TEXT2, lw=1)
    axs[1, 1].set_xlabel("Latitude (°N)")
    axs[1, 1].set_ylabel("Residual")
    for ax, lab in zip(axs.flat, "abcd"):
        panel_label(ax, lab)
    fig.suptitle(title, fontsize=9)
    savefig(fig, out)


def fig_maps(seedmean, df_meta, best_base, out, title):
    lon = df_meta.loc[seedmean.index, "lon"].values
    lat = df_meta.loc[seedmean.index, "lat"].values
    y = seedmean["y_true"].values
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.7), constrained_layout=True)
    lim = np.percentile(np.abs(np.r_[seedmean[PROPOSED] - y, seedmean[best_base] - y]), 98)
    sc = None
    for ax, m, lab in [(axs[0], best_base, "a"), (axs[1], PROPOSED, "b")]:
        sc = ax.scatter(lon, lat, c=seedmean[m].values - y, cmap=DIV, vmin=-lim, vmax=lim, s=6)
        ax.set_title(f"({lab}) Residual: {LABEL.get(m, m)}", fontsize=8, loc="left")
    fig.colorbar(sc, ax=axs[:2], shrink=0.8, label="pred − obs (PSS-78)")
    gain = np.abs(seedmean[best_base].values - y) - np.abs(seedmean[PROPOSED].values - y)
    lg = np.percentile(np.abs(gain), 98)
    sc2 = axs[2].scatter(lon, lat, c=gain, cmap=DIV.reversed(), vmin=-lg, vmax=lg, s=6)
    axs[2].set_title("(c) |e| best baseline − |e| proposed", fontsize=8, loc="left")
    fig.colorbar(sc2, ax=axs[2], shrink=0.8, label="> 0: proposed better")
    for ax in axs:
        ax.set_xlim(-61, -9)
        ax.set_ylim(39.5, 65.5)
        geo_ticks(ax)
    for ax in axs[1:]:
        ax.set_ylabel("")
    fig.suptitle(title, fontsize=9)
    savefig(fig, out)


def fig_intervals(pp, cal_df, out, title):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True, gridspec_kw={"width_ratios": [2, 1]})
    o = np.argsort(pp["y_true"].values)
    x = np.arange(len(o))
    axs[0].fill_between(x, pp["lo"].values[o], pp["hi"].values[o], color="#cce3fd", label="95% conformal PI")
    axs[0].plot(x, pp["y_pred"].values[o], color=ACCENT, lw=0.8, label="Prediction")
    axs[0].scatter(x, pp["y_true"].values[o], s=2, color=TEXT, label="Observed", zorder=3)
    axs[0].set_xlabel("Profiles (sorted by observed)")
    axs[0].set_ylabel("Salinity (PSS-78)")
    axs[0].legend(loc="upper left")
    nominal = cal_df.index.values.astype(float)
    axs[1].plot([0.45, 1], [0.45, 1], color=TEXT2, ls="--", lw=1, label="Ideal")
    axs[1].errorbar(nominal, cal_df["mean"], yerr=cal_df["sd"].fillna(0), fmt="o-", color=ACCENT, lw=1.5, ms=4,
                    capsize=2, label="PhyStack-RK")
    axs[1].set_xlabel("Nominal coverage")
    axs[1].set_ylabel("Empirical coverage")
    axs[1].legend()
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    fig.suptitle(title, fontsize=9)
    savefig(fig, out)


def fig_bar_ci(tab, out, title, xlabel="RMSE (PSS-78)", highlight=None):
    tab = tab.sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 0.3 * len(tab) + 1.0))
    cols = [ACCENT if (highlight and i in highlight) else "#c4c4c4" for i in tab.index]
    ax.barh(range(len(tab)), tab["mean"], xerr=tab["sd"].fillna(0), color=cols, height=0.65,
            error_kw={"lw": 1, "capsize": 2, "ecolor": TEXT2})
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(tab.index, fontsize=8)
    ax.set_xlabel(xlabel)
    for i, v in enumerate(tab["mean"]):
        ax.text(v, i + 0.3, f"{v:.4f}", va="center", fontsize=6.5, color=TEXT2)
    ax.set_title(title, fontsize=9)
    savefig(fig, out)


def fig_forest(boot, out, title):
    boot = boot.sort_values("delta_RMSE")
    fig, ax = plt.subplots(figsize=(5.0, 0.3 * len(boot) + 1.2))
    y = np.arange(len(boot))
    ax.errorbar(boot["delta_RMSE"], y, xerr=[boot["delta_RMSE"] - boot["ci_low"], boot["ci_high"] - boot["delta_RMSE"]],
                fmt="o", color=ACCENT, ms=4, lw=1.2, capsize=2)
    ax.axvline(0, color=TEXT2, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(m, m) for m in boot.index], fontsize=8)
    ax.set_xlabel("ΔRMSE = RMSE(baseline) − RMSE(PhyStack-RK)\n(float-cluster bootstrap 95% CI; > 0 favours proposed)")
    ax.set_title(title, fontsize=9)
    savefig(fig, out)


# --------------------------------------------------------------------------- one (scheme, target) block
def analyse_block(fold_df, pred_df, df_meta, scheme, target, cfg, out_dir, logger, sheets):
    n_folds = int(cfg.get("outer_folds", 5))
    F = fold_df[(fold_df.scheme == scheme) & (fold_df.target == target)].copy()
    P = pred_df[(pred_df.scheme == scheme) & (pred_df.target == target)].copy()
    if F.empty:
        return None
    tag = f"{scheme}_{target}"
    short = f"{'FG' if scheme == 'float_group' else 'SB'}_{target}"
    td = Path(out_dir) / "analysis" / scheme / target / "tables"
    fd = Path(out_dir) / "analysis" / scheme / target / "figures"
    ttl = f"{TLAB[target]} | {SCHEME_LABEL.get(scheme, scheme)}"
    comp = _complete_seeds(F, n_folds)
    models_all = _order(sorted(F.model.unique()))
    main_models = [m for m in models_all if m != ABLATION_RAW]

    # ---- 1. pooled out-of-fold metrics per seed -> mean, SD, 95% CI over seeds
    rows = []
    for m in models_all:
        for s in comp[comp.model == m].seed:
            q = P[(P.model == m) & (P.seed == s)]
            rows.append(dict(model=m, seed=s, **regression_metrics(q.y_true.values, q.y_pred.values)))
    pooled = pd.DataFrame(rows)
    if pooled.empty:
        logger.info(f"[{tag}] no complete seed yet - only fold-level tables are produced")
    else:
        _write(pooled, td / "table_pooled_oof_metrics_per_seed", index=False)
        summ = []
        for m, g in pooled.groupby("model"):
            row = {"model": LABEL.get(m, m), "n_seeds": len(g)}
            for met in METRICS:
                mean, sd, lo, hi = mean_ci(g[met].values)
                row.update({f"{met}_mean": mean, f"{met}_sd": sd, f"{met}_ci_low": lo, f"{met}_ci_high": hi})
            summ.append(row)
        summ = pd.DataFrame(summ).sort_values("RMSE_mean").reset_index(drop=True)
        summ.insert(1, "rank_RMSE", np.arange(1, len(summ) + 1))
        _write(summ, td / "table_main_performance", index=False,
               caption=f"Pooled out-of-fold performance ({ttl}); mean, SD and 95% CI over seeds", label=f"tab:main_{tag}")
        sheets[f"{short}_main"] = summ
        pub = pd.DataFrame({"Model": summ["model"]})
        for met in ["RMSE", "MAE", "R2", "KGE", "Bias", "d_Willmott"]:
            pub[met] = [f"{a:.4f} ± {b:.4f}" if not np.isnan(b) else f"{a:.4f}" for a, b in zip(summ[f"{met}_mean"], summ[f"{met}_sd"])]
        _write(pub, td / "table_main_performance_publication", index=False,
               caption=f"Mean ± SD over seeds of pooled out-of-fold metrics ({ttl})", label=f"tab:pub_{tag}")

    # ---- 2. fold-level summary
    fl = F.groupby("model")[["RMSE", "MAE", "R2", "KGE", "Bias"]].agg(["mean", "std"])
    fl.columns = [f"{a}_{b}" for a, b in fl.columns]
    _write(fl.sort_values("RMSE_mean"), td / "table_fold_level_metrics")

    # ---- 3. Friedman / Nemenyi / pairwise tests on blocks (seed x fold)
    stat_summary = {}
    for met in ["RMSE", "MAE"]:
        wide = F[F.model.isin(main_models)].pivot_table(index=["seed", "fold"], columns="model", values=met).dropna()
        if wide.shape[0] >= 3 and wide.shape[1] >= 3 and PROPOSED in wide.columns:
            fr = friedman_nemenyi(wide)
            stat_summary[met] = {k: v for k, v in fr.items() if k not in ("avg_rank", "nemenyi")}
            fr["avg_rank"].rename("avg_rank").to_frame().to_csv(td / f"table_friedman_avg_ranks_{met}.csv")
            if fr["nemenyi"] is not None:
                fr["nemenyi"].to_csv(td / f"table_nemenyi_pvalues_{met}.csv")
            pw = pairwise_vs_reference(wide, PROPOSED, F.n_train.mean(), F.n_test.mean())
            pw.insert(0, "competitor_label", pw["competitor"].map(lambda m: LABEL.get(m, m)))
            _write(pw, td / f"table_pairwise_tests_{met}", index=False,
                   caption=f"PhyStack-RK vs. competitors on fold {met} ({ttl}): Wilcoxon signed-rank (Holm), "
                           f"Nadeau-Bengio corrected t-test (Holm), effect sizes", label=f"tab:pw_{met}_{tag}")
            sheets[f"{short}_tests_{met}"] = pw
            if met == "RMSE":
                fig_cd(fr["avg_rank"], fr["CD"], fd / "fig_res_02_critical_difference",
                       f"{ttl}: Friedman χ² = {fr['chi2']:.1f}, p = {_sci(fr['p'])}, Kendall's W = {fr['kendall_W']:.2f}, "
                       f"N = {fr['N_blocks']} (seed × fold)")
                if fr["nemenyi"] is not None:
                    order = list(fr["avg_rank"].index)
                    fig_heat(fr["nemenyi"].loc[order, order], fd / "fig_res_03_nemenyi_heatmap", f"Nemenyi post-hoc ({ttl})")
    with open(td / "stats_friedman_summary.json", "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=1)
    fig_box(F[F.model.isin(main_models)], main_models, fd / "fig_res_01_fold_boxplots", f"Fold-level performance ({ttl})")

    # ---- seed-averaged OOF predictions over seeds complete for every main model
    seeds_common = None
    for m in main_models:
        s = set(comp[comp.model == m].seed)
        seeds_common = s if seeds_common is None else seeds_common & s
    seeds_common = sorted(seeds_common or [])
    if not seeds_common or PROPOSED not in main_models:
        logger.info(f"[{tag}] waiting for a seed that is complete for all models - advanced analysis skipped")
        return stat_summary
    Pc = P[P.seed.isin(seeds_common)]
    seedmean = Pc[Pc.model.isin(main_models)].pivot_table(index="sample_id", columns="model", values="y_pred", aggfunc="mean")
    seedmean["y_true"] = Pc.groupby("sample_id").y_true.first()
    seedmean.to_csv(td / "oof_predictions_seed_mean.csv")

    # ---- 4. float-cluster bootstrap of delta RMSE
    clusters = df_meta.loc[seedmean.index, "platform"].values
    boot = {}
    ref = {s: P[(P.model == PROPOSED) & (P.seed == s)].set_index("sample_id").loc[seedmean.index] for s in seeds_common}
    for m in main_models:
        if m == PROPOSED:
            continue
        comp_p = [P[(P.model == m) & (P.seed == s)].set_index("sample_id").loc[seedmean.index].y_pred.values for s in seeds_common]
        boot[m] = cluster_bootstrap_delta(np.array([ref[s].y_true.values for s in seeds_common]),
                                          np.array([ref[s].y_pred.values for s in seeds_common]), np.array(comp_p),
                                          clusters, int(cfg.get("n_bootstrap", 2000)), 0)
    boot = pd.DataFrame(boot).T
    _write(boot, td / "table_cluster_bootstrap_deltaRMSE", caption=f"Float-cluster bootstrap 95% CI of RMSE difference ({ttl})")
    sheets[f"{short}_bootstrap"] = boot.reset_index()
    fig_forest(boot, fd / "fig_res_15_bootstrap_forest", f"Paired cluster bootstrap ({ttl})")

    # ---- 5. Taylor statistics and residual spatial autocorrelation
    ts = pd.DataFrame({m: taylor_stats(seedmean.y_true.values, seedmean[m].values) for m in main_models}).T
    _write(ts, td / "table_taylor_statistics")
    fig_taylor(ts, fd / "fig_res_04_taylor_diagram", f"Taylor diagram ({ttl})")
    lon = df_meta.loc[seedmean.index, "lon"].values
    lat = df_meta.loc[seedmean.index, "lat"].values
    W = knn_weights(np.c_[lon * np.cos(np.deg2rad(lat)), lat], k=8)
    mor = pd.DataFrame({m: morans_i(seedmean[m].values - seedmean.y_true.values, W, 499) for m in main_models}).T
    _write(mor, td / "table_residual_morans_I", caption=f"Moran's I of out-of-fold residuals, kNN k = 8 ({ttl})")
    sheets[f"{short}_moransI"] = mor.reset_index()

    # ---- 6. prediction-level figures
    rank = seedmean[main_models].apply(lambda c: _rmse(c, seedmean.y_true)).sort_values()
    others = [m for m in rank.index if m != PROPOSED]
    best_base = others[0]
    fig_obs_pred(seedmean, [PROPOSED] + others[:3], fd / "fig_res_05_observed_vs_predicted", f"Seed-averaged OOF predictions ({ttl})")
    fig_resid(seedmean, df_meta, fd / "fig_res_06_residual_diagnostics_proposed", f"PhyStack-RK residual diagnostics ({ttl})")
    fig_maps(seedmean, df_meta, best_base, fd / "fig_res_07_spatial_residual_maps", f"Spatial residuals ({ttl})")
    band = pd.cut(df_meta.loc[seedmean.index, "lat"], [40, 45, 50, 55, 60, 65], include_lowest=True)
    sq = seedmean[main_models].sub(seedmean.y_true, axis=0).pow(2)
    lb = sq.groupby(band.values, observed=True).mean().pow(0.5)
    _write(lb.T, td / "table_rmse_by_latitude_band")
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    xs = np.arange(len(lb.index))
    for m in main_models:
        if m in (PROPOSED, best_base):
            continue
        ax.plot(xs, lb[m].values, "-", color=BASE_GREY, lw=0.8, alpha=0.6)
    ax.plot(xs, lb[best_base].values, "s--", color=CAT[1], lw=1.4, ms=4, label=f"Best baseline: {LABEL.get(best_base)}")
    ax.plot(xs, lb[PROPOSED].values, "o-", color=ACCENT, lw=2, ms=5, label=LABEL[PROPOSED], zorder=5)
    ax.plot([], [], "-", color=BASE_GREY, lw=0.8, label="Other baselines")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(i) for i in lb.index], fontsize=7)
    ax.set_xlabel("Latitude band (°N)")
    ax.set_ylabel("RMSE (PSS-78)")
    ax.legend(fontsize=7)
    ax.set_title(f"Error by latitude band ({ttl})", fontsize=8)
    savefig(fig, fd / "fig_res_16_rmse_by_latitude_band")
    if not pooled.empty:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ordm = pooled[pooled.model.isin(main_models)].groupby("model").RMSE.mean().sort_values(ascending=False).index
        for i, m in enumerate(ordm):
            v = pooled[pooled.model == m].RMSE.values
            c = ACCENT if m == PROPOSED else BASE_GREY
            ax.hlines(i, v.min(), v.max(), color=c, lw=1)
            ax.scatter(v, np.full(len(v), i), s=14, color=c, zorder=3)
        ax.set_yticks(range(len(ordm)))
        ax.set_yticklabels([LABEL.get(m, m) for m in ordm], fontsize=8)
        ax.set_xlabel("Pooled OOF RMSE of each seed")
        ax.set_title(f"Seed stability ({ttl})", fontsize=9)
        savefig(fig, fd / "fig_res_12_seed_stability")

    # ---- 7. proposed model: uncertainty, ablation, weights, attention
    recs_p = [r for r in cfg["_recs"] if r["model"] == PROPOSED and r["scheme"] == scheme and r["target"] == target]
    PP = Pc[Pc.model == PROPOSED]
    if "lo" in PP.columns:
        alpha = cfg.get("alpha", 0.05)
        unc = []
        for s, g in PP.groupby("seed"):
            im = interval_metrics(g.y_true, g.lo, g.hi, alpha)
            ia = interval_metrics(g.y_true, g.lo_abs, g.hi_abs, alpha)
            unc.append({"seed": s, **{f"adaptive_{k}": v for k, v in im.items()},
                        **{f"absolute_{k}": v for k, v in ia.items()}, "CRPS": crps_gaussian(g.y_true, g.y_pred, g.sigma)})
        uu = pd.DataFrame(unc).drop(columns="seed").agg(["mean", "std"]).T
        _write(uu, td / "table_uncertainty_proposed", caption=f"Split-conformal interval quality of PhyStack-RK, 95% nominal ({ttl})")
        sheets[f"{short}_uncertainty"] = uu.reset_index()
        cal = pd.DataFrame([r["calibration"] for r in recs_p if "calibration" in r and r["seed"] in seeds_common])
        cal_df = cal.agg(["mean", "std"]).T.rename(columns={"std": "sd"})
        cal_df.index = cal_df.index.astype(float)
        cal_df = cal_df.sort_index()
        _write(cal_df, td / "table_calibration_curve")
        fig_intervals(PP[PP.seed == seeds_common[0]], cal_df, fd / "fig_res_08_prediction_intervals",
                      f"PhyStack-RK uncertainty ({ttl}, seed {seeds_common[0]})")
        # ablation (component predictions stored inside every proposed unit)
        abl_cols = {"PhyStack-RK (full)": "y_pred", "w/o residual kriging": "stack"}
        abl_cols.update({c.replace("abl_", ""): c for c in PP.columns if c.startswith("abl_")})
        abl_cols.update({f"{c.replace('base_', '')} only": c for c in PP.columns if c.startswith("base_")})
        arows = []
        for s, g in PP.groupby("seed"):
            for name, c in abl_cols.items():
                if c in g and g[c].notna().all():
                    arows.append({"variant": name, "seed": s, **regression_metrics(g.y_true, g[c])})
        # raw-feature variant runs on a subset of seeds: compare it with the full model on the SAME seeds
        raw_name, full_matched = "w/o physics features (raw inputs)", "PhyStack-RK (full, seeds matched to raw)"
        raw_seeds = []
        if ABLATION_RAW in set(comp.model):
            raw_seeds = sorted(set(comp[comp.model == ABLATION_RAW].seed) & set(PP.seed))
            for s in raw_seeds:
                q = P[(P.model == ABLATION_RAW) & (P.seed == s)]
                arows.append({"variant": raw_name, "seed": s,
                              **regression_metrics(q.y_true.values, q.y_pred.values)})
            if raw_seeds and set(raw_seeds) != set(PP.seed):
                for s in raw_seeds:
                    g = PP[PP.seed == s]
                    arows.append({"variant": full_matched, "seed": s, **regression_metrics(g.y_true, g.y_pred)})
        ab = pd.DataFrame(arows)
        abs_ = ab.groupby("variant")[["RMSE", "MAE", "R2", "KGE"]].agg(["mean", "std"])
        abs_.columns = [f"{a}_{b}" for a, b in abs_.columns]
        abs_["n_seeds"] = ab.groupby("variant").seed.nunique()
        abs_ = abs_.sort_values("RMSE_mean")
        full_f = PP.groupby(["seed", "fold"]).apply(lambda g: _rmse(g.y_pred, g.y_true))
        pv = {}
        for name, c in abl_cols.items():
            if c == "y_pred" or c not in PP:
                continue
            v = PP.groupby(["seed", "fold"]).apply(lambda g, c=c: _rmse(g[c], g.y_true))
            try:
                pv[name] = stats.wilcoxon(full_f.values, v.loc[full_f.index].values).pvalue
            except ValueError:
                pv[name] = np.nan
        if raw_seeds:
            raw_f = (P[(P.model == ABLATION_RAW) & P.seed.isin(raw_seeds)]
                     .groupby(["seed", "fold"]).apply(lambda g: _rmse(g.y_pred, g.y_true)))
            idx = raw_f.index.intersection(full_f.index)
            try:
                pv[raw_name] = stats.wilcoxon(full_f.loc[idx].values, raw_f.loc[idx].values).pvalue
            except ValueError:
                pv[raw_name] = np.nan
        abs_["wilcoxon_p_vs_full"] = pd.Series(pv)
        _write(abs_, td / "table_ablation",
               caption=f"Ablation study of PhyStack-RK ({ttl}); Wilcoxon signed-rank on paired seed x fold RMSE. "
                       f"The raw-feature variant is paired with the full model on the same seeds")
        sheets[f"{short}_ablation"] = abs_.reset_index()
        tab = abs_.rename(columns={"RMSE_mean": "mean", "RMSE_std": "sd"})[["mean", "sd"]]
        fig_bar_ci(tab, fd / "fig_res_09_ablation", f"Ablation, mean ± SD over seeds ({ttl})", highlight={"PhyStack-RK (full)"})
    wrows = []
    for r in recs_p:
        inf = r.get("info", {})
        row = {"seed": r["seed"], "fold": r["fold"], "rk_lambda": inf.get("rk_lambda")}
        for b, w in zip(inf.get("bases", []), inf.get("weights", [])):
            row[f"w_{b}"] = w
        wrows.append(row)
    wdf = pd.DataFrame(wrows)
    if not wdf.empty:
        _write(wdf.describe().T, td / "table_stacking_weights_lambda")
        wdf.to_csv(td / "stacking_weights_lambda_per_fold.csv", index=False)
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        cols = [c for c in wdf.columns if c.startswith("w_")] + ["rk_lambda"]
        bp = ax.boxplot([wdf[c].dropna().values for c in cols], patch_artist=True, widths=0.55, medianprops={"color": TEXT})
        for b in bp["boxes"]:
            b.set_facecolor("#9dc8f7")
            b.set_edgecolor(TEXT2)
        ax.set_xticks(range(1, len(cols) + 1))
        ax.set_xticklabels([f"w({c[2:]})" if c.startswith("w_") else "λ (kriging)" for c in cols], rotation=25, ha="right")
        ax.set_ylabel("Value across folds × seeds")
        ax.set_title(f"Meta-learner weights and kriging shrinkage ({ttl})", fontsize=8)
        savefig(fig, fd / "fig_res_10_stacking_weights_lambda")
    att = [r["extra"]["attn_mean"] for r in recs_p if (r.get("extra") or {}).get("attn_mean") is not None]
    if att:
        A = np.array(att)
        fig, ax = plt.subplots(figsize=(3.4, 3.9), constrained_layout=True)
        ax.fill_betweenx(PRESSURES, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color="#cce3fd", label="±1 SD")
        ax.plot(A.mean(0), PRESSURES, color=ACCENT, label="Mean")
        ax.axvline(1 / A.shape[1], color=TEXT2, ls="--", lw=1, label="Uniform")
        ax.invert_yaxis()
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel("DAPT attention weight")
        ax.set_ylabel("Pressure (dbar)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, handlelength=1.5, columnspacing=1.0)
        ax.set_title(f"Depth attention ({TLAB[target]}, {SCHEME_LABEL.get(scheme, scheme)})", fontsize=8)
        savefig(fig, fd / "fig_res_11_dapt_depth_attention")
        pd.DataFrame({"pressure_dbar": PRESSURES, "attn_mean": A.mean(0), "attn_sd": A.std(0)}).to_csv(
            td / "table_dapt_attention.csv", index=False)

    # ---- 8. learning curves (first common seed, fold 0)
    hist = {}
    for r in cfg["_recs"]:
        if r["scheme"] == scheme and r["target"] == target and r["model"] in ("MLP", "CNN1D", PROPOSED) \
                and r["fold"] == 0 and r["seed"] == seeds_common[0] and "nn_history" in r:
            hist[r["model"]] = r["nn_history"]
    if hist:
        fig, axs = plt.subplots(1, len(hist), figsize=(2.6 * len(hist), 2.6), constrained_layout=True)
        axs = np.atleast_1d(axs)
        for ax, (m, h) in zip(axs, hist.items()):
            ax.plot(h["train"], color=BASE_GREY, lw=1.2, label="Training loss")
            ax.plot(h["val"], color=ACCENT, lw=1.2, label="Validation MSE")
            ax.set_yscale("log")
            ax.set_xlabel("Epoch")
            ax.set_title("DAPT (inside PhyStack-RK)" if m == PROPOSED else LABEL.get(m, m), fontsize=8)
        for ax, lab in zip(axs, "abcdef"):
            panel_label(ax, lab)
        axs[0].set_ylabel("Loss (standardised target)")
        axs[0].legend(fontsize=7)
        savefig(fig, fd / "fig_res_13_learning_curves")

    # ---- 9. computational cost
    cost = F.groupby("model")[["time_tune_s", "time_fit_s", "time_predict_s"]].mean()
    cost["time_total_s"] = cost.sum(1)
    cost = cost.join(F.groupby("model").RMSE.mean().rename("fold_RMSE_mean"))
    _write(cost.sort_values("time_total_s"), td / "table_computational_cost")
    LABEL_OFFSET = {"CNN1D": (3, -9)}  # avoids overlap with the CatBoost label
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for m in [m for m in main_models if m in cost.index]:
        row = cost.loc[m]
        ax.scatter(row.time_total_s, row.fold_RMSE_mean, s=36, color=ACCENT if m == PROPOSED else BASE_GREY, zorder=3)
        ax.annotate(LABEL.get(m, m), (row.time_total_s, row.fold_RMSE_mean), fontsize=7,
                    xytext=LABEL_OFFSET.get(m, (3, 3)), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean wall time per outer fold (s; tuning + fit + predict)")
    ax.set_ylabel("Mean fold RMSE")
    ax.set_title(f"Accuracy–cost trade-off ({ttl})", fontsize=8)
    savefig(fig, fd / "fig_res_14_accuracy_vs_cost")
    return stat_summary


def scheme_comparison(fold_df, out_dir):
    if fold_df.scheme.nunique() < 2:
        return
    fd = Path(out_dir) / "analysis" / "cross_scheme"
    for target in fold_df.target.unique():
        T = fold_df[(fold_df.target == target) & (fold_df.model != ABLATION_RAW)]
        g = T.groupby(["model", "scheme"]).RMSE.mean().unstack().dropna()
        if g.shape[1] < 2 or g.empty:
            continue
        g = g.sort_values(g.columns[0])
        _write(g, fd / f"table_rmse_by_scheme_{target}")
        fig, ax = plt.subplots(figsize=(5.8, 3.3))
        x = np.arange(len(g))
        w = 0.38
        for j, sc in enumerate(g.columns):
            ax.bar(x + (j - 0.5) * w, g[sc].values, width=w - 0.03, color=CAT[j], label=SCHEME_LABEL.get(sc, sc))
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL.get(m, m) for m in g.index], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Mean fold RMSE")
        ax.legend()
        ax.set_title(f"Sensitivity to the validation design ({TLAB[target]})", fontsize=9)
        savefig(fig, fd / f"fig_cross_scheme_{target}")


def _md(df):
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_summary_md(ad, summary):
    lines = ["# Results summary (auto-generated)", ""]
    for p in sorted(ad.glob("*/*/tables/table_main_performance_publication.csv")):
        scheme, target = p.parts[-4], p.parts[-3]
        lines += [f"## {SCHEME_LABEL.get(scheme, scheme)} | {target}", "", _md(pd.read_csv(p)), ""]
        pw = p.parent / "table_pairwise_tests_RMSE.csv"
        if pw.exists():
            d = pd.read_csv(pw)[["competitor_label", "rel_improvement_%", "wins", "losses", "wilcoxon_p_holm",
                                 "NB_p_holm", "cliffs_delta", "cliffs_mag"]]
            lines += ["PhyStack-RK vs competitors (fold-level RMSE):", "", _md(d), ""]
        s = (summary.get(f"{scheme}/{target}") or {}).get("RMSE")
        if s:
            lines += [f"Friedman chi2 = {s['chi2']:.2f}, p = {s['p']:.2e}; Iman-Davenport F = {s['iman_davenport_F']:.2f} "
                      f"(p = {s['p_ID']:.2e}); Kendall W = {s['kendall_W']:.3f}; Nemenyi CD = {s['CD']:.3f} "
                      f"(N = {s['N_blocks']} seed x fold blocks).", ""]
        ab = p.parent / "table_ablation.csv"
        if ab.exists():
            lines += ["Ablation:", "", _md(pd.read_csv(ab)), ""]
        un = p.parent / "table_uncertainty_proposed.csv"
        if un.exists():
            lines += ["Uncertainty (95% split-conformal):", "", _md(pd.read_csv(un)), ""]
    (ad / "RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(df_meta, cfg, out_dir, logger):
    set_style(cfg.get("dpi", 600))
    recs = load_runs(out_dir)
    if not recs:
        logger.info("No finished units yet - nothing to analyse.")
        return
    cfg = dict(cfg)
    cfg["_recs"] = recs
    fold_df, pred_df = tables_from_runs(recs)
    ad = Path(out_dir) / "analysis"
    ad.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(ad / "all_fold_metrics.csv", index=False)
    keep = [c for c in pred_df.columns if c in ("scheme", "target", "seed", "fold", "model", "sample_id", "y_true", "y_pred",
                                                "lo", "hi", "stack", "rk_corr")]
    pred_df[keep].to_csv(ad / "all_oof_predictions.csv.gz", index=False, compression="gzip")
    meta = df_meta.set_index("sample_id")
    progress = fold_df.groupby(["scheme", "target", "model"]).size().unstack(0)
    progress.to_csv(ad / "progress_units_done.csv")
    sheets = {"progress": progress.reset_index(), "fold_metrics": fold_df}
    summary = {}
    for scheme in fold_df.scheme.unique():
        for target in TARGETS:
            try:
                summary[f"{scheme}/{target}"] = analyse_block(fold_df, pred_df, meta, scheme, target, cfg, out_dir, logger, sheets)
            except Exception as exc:
                logger.exception(f"analysis failed for {scheme}/{target}: {exc}")
    try:
        scheme_comparison(fold_df, out_dir)
    except Exception as exc:
        logger.exception(f"cross-scheme comparison failed: {exc}")
    try:
        with pd.ExcelWriter(ad / "ALL_RESULTS.xlsx") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    except Exception as exc:
        logger.warning(f"Excel export failed: {exc}")
    write_summary_md(ad, summary)
    logger.info(f"Analysis finished -> {ad}")
