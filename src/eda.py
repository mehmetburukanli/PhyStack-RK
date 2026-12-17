"""Exploratory data analysis: publication figures + statistical tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .cv import make_groups, seeded_group_kfold
from .data import PRESSURES, TARGETS, TCOLS
from .features import build_features, physics_features
from .plotting import ACCENT, BASE_GREY, CAT, DIV, SEQ, TEXT2, panel_label, plt, savefig, set_style
from .stats_tests import descriptive, knn_weights, morans_i

TLAB = {"S100": "S$_{100}$ (PSS-78)", "S1050": "S$_{10–50}$ (PSS-78)"}
TNAME = {"S100": "S$_{100}$", "S1050": "S$_{10–50}$"}


def lon_fmt(v, _=None):
    """Tick label for longitude in degrees (west negative)."""
    return f"{abs(v):.0f}°W" if v < 0 else (f"{v:.0f}°E" if v > 0 else "0°")


def lat_fmt(v, _=None):
    """Tick label for latitude in degrees (south negative)."""
    return f"{abs(v):.0f}°S" if v < 0 else f"{v:.0f}°N"


def geo_ticks(ax):
    """Label map axes as longitude and latitude with hemisphere letters."""
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lon_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_fmt))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def _coast(csv_path):
    root = Path(csv_path).parents[1]
    hits = list(root.rglob("coastlineWorld_oce.npz"))
    if not hits:
        return None
    d = np.load(hits[0])
    return d["lon"].astype(float), d["lat"].astype(float)


def _map_axes(ax, coast):
    if coast is not None:
        ax.plot(coast[0], coast[1], color="#555555", lw=0.6)
        ax.fill(coast[0], coast[1], color="#e9e9e9", lw=0)
    ax.set_xlim(-61, -9)
    ax.set_ylim(39.5, 65.5)
    ax.set_aspect(1 / np.cos(np.deg2rad(52.5)))
    geo_ticks(ax)


def _to_latex(df, path, caption="", label=""):
    try:
        df.to_latex(path, float_format="%.4f", caption=caption, label=label)
    except Exception:
        pass


def run_eda(df: pd.DataFrame, csv_path, out_dir, cfg, logger):
    set_style(cfg.get("dpi", 600))
    fd = Path(out_dir) / "eda" / "figures"
    td = Path(out_dir) / "eda" / "tables"
    fd.mkdir(parents=True, exist_ok=True)
    td.mkdir(parents=True, exist_ok=True)
    coast = _coast(csv_path)
    T = df[TCOLS].values
    X = build_features(df, "full")
    phys = physics_features(T)

    # ---------------- Tables
    desc = pd.DataFrame({c: descriptive(df[c]) for c in TARGETS + ["T10", "T100", "T200", "lat", "lon", "doy"]}).T
    desc.to_csv(td / "table_descriptive_targets.csv")
    _to_latex(desc, td / "table_descriptive_targets.tex", "Descriptive statistics and normality tests", "tab:desc")
    pd.DataFrame({c: descriptive(phys[c]) for c in phys.columns}).T.to_csv(td / "table_descriptive_physics_features.csv")
    summ = {"n_profiles": len(df), "n_floats": df.platform.nunique(),
            "profiles_per_float_median": df.groupby("platform").size().median(),
            "profiles_per_float_max": df.groupby("platform").size().max(),
            "date_min": str(df.time.min()), "date_max": str(df.time.max()),
            "lat_range": f"{df.lat.min():.2f}-{df.lat.max():.2f}", "lon_range": f"{df.lon.min():.2f}-{df.lon.max():.2f}",
            "n_features_full": X.shape[1]}
    pd.Series(summ).to_csv(td / "table_dataset_summary.csv", header=["value"])
    # correlations
    corr_rows = []
    for c in list(phys.columns) + ["lat", "lon", "doy"]:
        v = phys[c] if c in phys else df[c]
        for t in TARGETS:
            r, pr = stats.pearsonr(v, df[t])
            rho, ps = stats.spearmanr(v, df[t])
            corr_rows.append({"feature": c, "target": t, "pearson_r": r, "pearson_p": pr, "spearman_rho": rho, "spearman_p": ps})
    pd.DataFrame(corr_rows).to_csv(td / "table_feature_target_correlations.csv", index=False)
    # VIF of physics + space-time descriptors
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        V = pd.concat([phys, df[["lat", "lon", "doy"]]], axis=1)
        V = (V - V.mean()) / (V.std() + 1e-12)
        V = V.loc[:, V.std() > 0]
        vif = pd.DataFrame({"feature": V.columns,
                            "VIF": [variance_inflation_factor(V.values, i) for i in range(V.shape[1])]})
        vif.sort_values("VIF", ascending=False).to_csv(td / "table_vif.csv", index=False)
    except Exception as e:
        logger.warning(f"VIF skipped: {e}")
    # spatial autocorrelation of targets
    W = knn_weights(np.c_[df.lon * np.cos(np.deg2rad(df.lat)), df.lat], k=8)
    mi = pd.DataFrame({t: morans_i(df[t].values, W, 999) for t in TARGETS}).T
    mi.to_csv(td / "table_morans_I_targets.csv")
    # latitude bands: Kruskal-Wallis
    band = pd.cut(df.lat, [40, 45, 50, 55, 60, 65], include_lowest=True)
    kw = {t: stats.kruskal(*[g[t].values for _, g in df.groupby(band, observed=True)]) for t in TARGETS}
    pd.DataFrame({t: {"H": v[0], "p": v[1]} for t, v in kw.items()}).T.to_csv(td / "table_kruskal_latband.csv")
    # outliers (|z| > 3 and IQR rule)
    out = {}
    for t in TARGETS:
        z = np.abs(stats.zscore(df[t]))
        q1, q3 = np.percentile(df[t], [25, 75])
        out[t] = {"n_|z|>3": int((z > 3).sum()), "n_IQR_outliers": int(((df[t] < q1 - 1.5 * (q3 - q1)) | (df[t] > q3 + 1.5 * (q3 - q1))).sum())}
    pd.DataFrame(out).T.to_csv(td / "table_outliers.csv")

    # ---------------- Figures
    # 1 study area / target maps
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for i, t in enumerate(TARGETS):
        ax = axs[i]
        _map_axes(ax, coast)
        sc = ax.scatter(df.lon, df.lat, c=df[t], cmap=SEQ, s=9, edgecolor="white", linewidth=0.3)
        fig.colorbar(sc, ax=ax, shrink=0.8, label=TLAB[t])
        panel_label(ax, "ab"[i])
    savefig(fig, fd / "fig_eda_01_study_area_targets")

    # 2 float trajectories
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    _map_axes(ax, coast)
    for j, (pl, g) in enumerate(df.sort_values("time").groupby("platform")):
        ax.plot(g.lon, g.lat, "-", lw=0.8, color=BASE_GREY, alpha=0.8)
    sc = ax.scatter(df.lon, df.lat, c=df.doy, cmap=SEQ, s=7, zorder=3, edgecolor="white", linewidth=0.2)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="Day of year 2023")
    ax.set_title(f"{df.platform.nunique()} floats, {len(df)} profiles", fontsize=9)
    savefig(fig, fd / "fig_eda_02_float_trajectories")

    # 3 temperature profiles
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, constrained_layout=True)
    norm = plt.Normalize(df.lat.min(), df.lat.max())
    for i in np.argsort(df.lat.values):
        axs[0].plot(T[i], PRESSURES, color=SEQ(norm(df.lat.values[i])), lw=0.4, alpha=0.6)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ)
    fig.colorbar(sm, ax=axs[0], label="Latitude (°N)", shrink=0.8)
    m, s = T.mean(0), T.std(0)
    q5, q95 = np.percentile(T, [5, 95], axis=0)
    axs[1].fill_betweenx(PRESSURES, q5, q95, color="#cce3fd", label="5–95%")
    axs[1].fill_betweenx(PRESSURES, m - s, m + s, color="#84b9f3", label="±1 SD")
    axs[1].plot(m, PRESSURES, color=ACCENT, label="Mean")
    axs[1].legend(loc="lower right")
    dT = np.gradient(T, PRESSURES, axis=1)
    for i in range(len(df)):
        axs[2].plot(dT[i], PRESSURES, color=BASE_GREY, lw=0.3, alpha=0.4)
    axs[2].plot(np.median(dT, 0), PRESSURES, color=ACCENT, label="Median")
    axs[2].set_xlim(np.percentile(dT, 0.5), np.percentile(dT, 99.5))
    axs[2].legend(loc="lower right")
    axs[0].set_ylabel("Pressure (dbar)")
    axs[0].invert_yaxis()
    for ax, lab, xl in zip(axs, "abc", ["Temperature (°C)", "Temperature (°C)", "dT/dp (°C dbar$^{-1}$)"]):
        ax.set_xlabel(xl)
        panel_label(ax, lab)
    savefig(fig, fd / "fig_eda_03_temperature_profiles")

    # 4 T-S diagrams
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for ax, t, tc, lab in [(axs[0], "S100", df["T100"], "T$_{100}$ (°C)"),
                           (axs[1], "S1050", df[[f"T{p}" for p in range(10, 51, 5)]].mean(1), "T$_{10–50}$ (°C)")]:
        sc = ax.scatter(df[t], tc, c=df.lat, cmap=SEQ, s=8, edgecolor="white", linewidth=0.2)
        ax.set_xlabel(TLAB[t])
        ax.set_ylabel(lab)
        r = stats.spearmanr(df[t], tc)[0]
        ax.set_title(f"Spearman ρ = {r:.3f}", fontsize=9)
    fig.colorbar(sc, ax=axs, label="Latitude (°N)", shrink=0.8)
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    savefig(fig, fd / "fig_eda_04_TS_diagrams")

    # 5 target distributions + Q-Q
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    for i, t in enumerate(TARGETS):
        x = df[t].values
        axs[0, i].hist(x, bins=35, density=True, color="#9dc8f7", edgecolor="white", linewidth=0.5)
        kde = stats.gaussian_kde(x)
        xs = np.linspace(x.min(), x.max(), 300)
        axs[0, i].plot(xs, kde(xs), color=ACCENT, label="KDE")
        axs[0, i].plot(xs, stats.norm.pdf(xs, x.mean(), x.std()), color=CAT[1], ls="--", lw=1.5, label="Normal fit")
        axs[0, i].set_xlabel(TLAB[t])
        axs[0, i].set_ylabel("Density")
        axs[0, i].legend()
        sw = stats.shapiro(x)
        axs[0, i].set_title(f"skew={stats.skew(x):.2f}, kurt={stats.kurtosis(x):.2f}, Shapiro p={sw[1]:.1e}", fontsize=8)
        (osm, osr), (sl, ic, rr) = stats.probplot(x, dist="norm")
        axs[1, i].scatter(osm, osr, s=6, color=ACCENT)
        axs[1, i].plot(osm, sl * osm + ic, color=CAT[1], lw=1.5)
        axs[1, i].set_xlabel("Theoretical quantiles")
        axs[1, i].set_ylabel("Ordered values")
        axs[1, i].set_title(f"Normal Q–Q, R² = {rr ** 2:.3f}", fontsize=8)
    for ax, lab in zip(axs.flat, "abcd"):
        panel_label(ax, lab)
    savefig(fig, fd / "fig_eda_05_target_distributions")

    # 6 correlation with depth
    fig, ax = plt.subplots(figsize=(3.6, 4.0), constrained_layout=True)
    for j, t in enumerate(TARGETS):
        pr = [stats.pearsonr(df[c], df[t])[0] for c in TCOLS]
        sr = [stats.spearmanr(df[c], df[t])[0] for c in TCOLS]
        ax.plot(pr, PRESSURES, color=CAT[j], label=f"{TNAME[t]}, Pearson")
        ax.plot(sr, PRESSURES, color=CAT[j], ls="--", label=f"{TNAME[t]}, Spearman")
    ax.invert_yaxis()
    ax.set_xlabel("Correlation with salinity")
    ax.set_ylabel("Pressure (dbar)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, handlelength=2.2, columnspacing=1.0)
    savefig(fig, fd / "fig_eda_06_correlation_vs_depth")

    # 7 correlation heatmap (descriptors + targets)
    C = pd.concat([phys, df[["lat", "lon", "doy"] + TARGETS]], axis=1).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(C.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)))
    ax.set_yticks(range(len(C)))
    ax.set_xticklabels(C.columns, rotation=90, fontsize=6.5)
    ax.set_yticklabels(C.columns, fontsize=6.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    savefig(fig, fd / "fig_eda_07_correlation_heatmap")
    C.to_csv(td / "table_spearman_matrix.csv")

    # 8 temporal coverage
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    wk = df.time.dt.isocalendar().week.astype(int)
    cnt = wk.value_counts().sort_index()
    axs[0].bar(cnt.index, cnt.values, color=ACCENT, width=0.8)
    axs[0].set_xlabel("ISO week (2023)")
    axs[0].set_ylabel("Profiles")
    for j, t in enumerate(TARGETS):
        axs[1].scatter(df.doy, df[t], s=5, color=CAT[j], alpha=0.6, label=TNAME[t])
    axs[1].set_xlabel("Day of year")
    axs[1].set_ylabel("Salinity (PSS-78)")
    axs[1].legend()
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    savefig(fig, fd / "fig_eda_08_temporal_coverage")

    # 9 empirical semivariogram
    xy = np.c_[df.lon * 111.32 * np.cos(np.deg2rad(df.lat)), df.lat * 110.57]
    from scipy.spatial.distance import pdist

    dist = pdist(xy)
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    bins = np.linspace(0, 1500, 26)
    rows = []
    for j, t in enumerate(TARGETS):
        gam = 0.5 * pdist(df[[t]].values, "sqeuclidean")
        idx = np.digitize(dist, bins)
        g = [gam[idx == b].mean() if (idx == b).sum() > 30 else np.nan for b in range(1, len(bins))]
        hc = 0.5 * (bins[1:] + bins[:-1])
        ax.plot(hc, g, "o-", color=CAT[j], ms=4, lw=1.5, label=f"{TNAME[t]} (Moran's I = {mi.loc[t, 'I']:.2f})")
        rows += [{"target": t, "lag_km": h, "semivariance": v} for h, v in zip(hc, g)]
    ax.set_xlabel("Lag distance (km)")
    ax.set_ylabel("Semivariance γ(h)")
    ax.legend()
    pd.DataFrame(rows).to_csv(td / "table_semivariogram.csv", index=False)
    savefig(fig, fd / "fig_eda_09_semivariogram")

    # 10 latitude-pressure section
    latb = np.arange(40, 65.1, 1.0)
    sec = np.full((len(latb) - 1, len(PRESSURES)), np.nan)
    for i in range(len(latb) - 1):
        msk = (df.lat >= latb[i]) & (df.lat < latb[i + 1])
        if msk.sum() >= 2:
            sec[i] = T[msk.values].mean(0)
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    cf = ax.contourf(0.5 * (latb[1:] + latb[:-1]), PRESSURES, sec.T, levels=16, cmap=SEQ)
    ax.invert_yaxis()
    ax.set_xlabel("Latitude (°N)")
    ax.set_ylabel("Pressure (dbar)")
    fig.colorbar(cf, ax=ax, label="Mean temperature (°C)")
    savefig(fig, fd / "fig_eda_10_latitude_pressure_section")

    # 11 functional PCA (eigen-profiles)
    Tc = T - T.mean(0)
    U, S, Vt = np.linalg.svd(Tc, full_matrices=False)
    ev = S ** 2 / np.sum(S ** 2)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    axs[0].bar(np.arange(1, 11), 100 * ev[:10], color=ACCENT)
    axs[0].plot(np.arange(1, 11), 100 * np.cumsum(ev[:10]), "o-", color=CAT[1], lw=1.5, label="Cumulative")
    axs[0].set_xlabel("Functional principal component")
    axs[0].set_ylabel("Explained variance (%)")
    axs[0].legend()
    for k in range(3):
        axs[1].plot(Vt[k], PRESSURES, color=CAT[k], label=f"FPC{k + 1} ({100 * ev[k]:.1f}%)")
    axs[1].invert_yaxis()
    axs[1].set_xlabel("Loading")
    axs[1].set_ylabel("Pressure (dbar)")
    axs[1].legend()
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    pd.DataFrame({"component": np.arange(1, len(ev) + 1), "explained": ev, "cumulative": np.cumsum(ev)}).to_csv(
        td / "table_fpca_variance.csv", index=False)
    savefig(fig, fd / "fig_eda_11_functional_pca")

    # 12 mutual information
    from sklearn.feature_selection import mutual_info_regression

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.6), constrained_layout=True)
    mi_rows = []
    for j, t in enumerate(TARGETS):
        mis = mutual_info_regression(X.values, df[t].values, random_state=0)
        s_ = pd.Series(mis, index=X.columns).sort_values(ascending=False)
        mi_rows.append(s_.rename(t))
        top = s_.head(20)[::-1]
        axs[j].barh(top.index, top.values, color=ACCENT, height=0.7)
        axs[j].set_xlabel(f"Mutual information with {t} (nats)")
        axs[j].tick_params(axis="y", labelsize=7)
        panel_label(axs[j], "ab"[j])
    pd.concat(mi_rows, axis=1).to_csv(td / "table_mutual_information.csv")
    savefig(fig, fd / "fig_eda_12_mutual_information")

    # 13 latitude band boxplots
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    labels = [str(c) for c in band.cat.categories]
    for j, t in enumerate(TARGETS):
        data = [df.loc[band == c, t].values for c in band.cat.categories]
        bp = axs[j].boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": TEXT2})
        for b in bp["boxes"]:
            b.set_facecolor("#9dc8f7")
            b.set_edgecolor(TEXT2)
        axs[j].set_xticklabels(labels, rotation=30, fontsize=7)
        axs[j].set_xlabel("Latitude band (°N)")
        axs[j].set_ylabel(TLAB[t])
        axs[j].set_title(f"Kruskal–Wallis H={kw[t][0]:.1f}, p={kw[t][1]:.1e}", fontsize=8)
        panel_label(axs[j], "ab"[j])
    savefig(fig, fd / "fig_eda_13_latitude_band_boxplots")

    # 14 pair plot of key descriptors
    key = pd.concat([phys[["leg0", "strat_10_200", "mld_t02", "inv_max"]], df[["lat", "S100"]]], axis=1)
    n = key.shape[1]
    fig, axs = plt.subplots(n, n, figsize=(7.2, 7.2))
    for i in range(n):
        for j in range(n):
            ax = axs[i, j]
            if i == j:
                ax.hist(key.iloc[:, i], bins=25, color="#9dc8f7", edgecolor="white", linewidth=0.3)
            else:
                ax.scatter(key.iloc[:, j], key.iloc[:, i], s=2, color=ACCENT, alpha=0.5)
            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(key.columns[j], fontsize=7)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(key.columns[i], fontsize=7)
            ax.tick_params(labelsize=6)
    savefig(fig, fd / "fig_eda_14_pairplot")

    # 15 cross-validation design
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for j, scheme in enumerate(["float_group", "spatial_block"]):
        g = make_groups(df, scheme, cfg.get("block_deg", 5.0))
        splits = seeded_group_kfold(g, int(cfg.get("outer_folds", 5)), int(cfg.get("seeds", [42])[0]))
        fold = np.zeros(len(df), int)
        for k, (_, te) in enumerate(splits):
            fold[te] = k
        _map_axes(axs[j], coast)
        for k in range(len(splits)):
            axs[j].scatter(df.lon[fold == k], df.lat[fold == k], s=9, color=CAT[k % len(CAT)],
                           marker="osD^v<>p"[k % 8], edgecolor="white", linewidth=0.2, label=f"Fold {k + 1}")
        axs[j].set_title({"float_group": "Float-grouped CV", "spatial_block": f"Spatial-block CV ({cfg.get('block_deg', 5.0):g}°)"}[scheme], fontsize=9)
        panel_label(axs[j], "ab"[j])
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    savefig(fig, fd / "fig_eda_15_cv_design")
    logger.info(f"EDA finished: {len(list(fd.glob('*.png')))} figures, {len(list(td.glob('*.csv')))} tables")
