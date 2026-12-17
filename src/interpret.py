"""Interpretability: SHAP analysis of the gradient-boosting branch fitted on all profiles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import TARGETS
from .models import DataBundle, build_model
from .plotting import ACCENT, SEQ, TEXT2, plt, savefig, set_style
from .utils import is_valid_json, read_json


TLAB = {"S100": "S$_{100}$", "S1050": "S$_{10-50}$"}


def _catboost_params(out_dir, target):
    """Median of the tuned numerical CatBoost hyper-parameters over all finished outer folds."""
    rows = []
    for p in (Path(out_dir) / "runs").rglob("CatBoost.json"):
        if f"/{target}/" in p.as_posix() and is_valid_json(p):
            rows.append(read_json(p).get("params", {}))
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out = {}
    for c in df.columns:
        v = df[c].dropna()
        out[c] = float(v.median()) if np.issubdtype(v.dtype, np.number) else v.mode().iloc[0]
    return out


def run_interpret(df, cfg, out_dir, logger):
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed - interpretability stage skipped")
        return
    set_style(cfg.get("dpi", 600))
    D = DataBundle(df, "full")
    D.groups = df["platform"].astype(str).values
    idx = np.arange(len(df))
    for target in cfg.get("targets", TARGETS):
        fd = Path(out_dir) / "interpretability" / target
        fd.mkdir(parents=True, exist_ok=True)
        y = df[target].values
        params = _catboost_params(out_dir, target)
        m = build_model("CatBoost", params, 42, cfg).fit(D, idx, y)
        expl = shap.TreeExplainer(m.est)
        sv = expl.shap_values(D.X)
        imp = pd.Series(np.abs(sv).mean(0), index=D.feature_names).sort_values(ascending=False)
        imp.rename("mean_|SHAP|").to_csv(fd / "table_shap_importance.csv")
        pd.Series(params).to_csv(fd / "catboost_params_used.csv", header=["value"])
        # beeswarm
        plt.figure()
        shap.summary_plot(sv, D.Xdf, max_display=20, show=False, cmap=SEQ, plot_size=(6.4, 5.6))
        fig = plt.gcf()
        fig.axes[0].set_title(f"SHAP values, CatBoost surrogate ({TLAB.get(target, target)})", fontsize=9)
        savefig(fig, fd / "fig_shap_beeswarm")
        # bar
        top = imp.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(4.6, 4.8))
        ax.barh(top.index, top.values, color=ACCENT, height=0.7)
        ax.set_xlabel("mean |SHAP| (PSS-78)")
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"Global importance ({TLAB.get(target, target)})", fontsize=9)
        savefig(fig, fd / "fig_shap_bar")
        # dependence plots of the three leading descriptors
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
        for ax, f in zip(axs, imp.index[:3]):
            j = D.feature_names.index(f)
            sc = ax.scatter(D.X[:, j], sv[:, j], c=df["lat"], cmap=SEQ, s=5)
            ax.axhline(0, color=TEXT2, lw=0.8)
            ax.set_xlabel(f)
            ax.set_ylabel("SHAP value")
        fig.colorbar(sc, ax=axs, shrink=0.8, label="Latitude (°N)")
        savefig(fig, fd / "fig_shap_dependence_top3")
        # grouped importance: raw profile vs physics descriptors vs space-time
        from .data import TCOLS
        from .features import SPATIAL_COLS, SPHERE_COLS

        grp = {"Raw temperature levels": [c for c in D.feature_names if c in TCOLS],
               "Space-time": [c for c in D.feature_names if c in SPATIAL_COLS + SPHERE_COLS]}
        grp["Physics descriptors"] = [c for c in D.feature_names if c not in grp["Raw temperature levels"] + grp["Space-time"]]
        g = pd.Series({k: imp[v].sum() for k, v in grp.items()})
        (g / g.sum()).rename("share_of_total_|SHAP|").to_csv(fd / "table_shap_group_share.csv")
        logger.info(f"Interpretability ({target}): top features {list(imp.index[:5])}")
