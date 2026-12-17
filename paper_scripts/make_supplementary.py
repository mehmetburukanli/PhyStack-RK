"""Collect supplementary figures and write supplementary LaTeX tables from pipeline outputs.

Usage:  python make_supplementary.py <results_dir> <supplementary_dir>
Reads only CSV/PDF/PNG files produced by the PhyStack-RK pipeline (run_all.py).
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

RES = Path(sys.argv[1])
OUT = Path(sys.argv[2])
(OUT / "figures").mkdir(parents=True, exist_ok=True)

A = RES / "analysis"
FIGS = {  # numbered in order of first citation in the main text
    "Figure_S1": RES / "eda/figures/fig_eda_03_temperature_profiles",
    "Figure_S2": RES / "eda/figures/fig_eda_04_TS_diagrams",
    "Figure_S3": RES / "eda/figures/fig_eda_06_correlation_vs_depth",
    "Figure_S4": RES / "eda/figures/fig_eda_09_semivariogram",
    "Figure_S5": RES / "eda/figures/fig_eda_11_functional_pca",
    "Figure_S6": A / "float_group/S100/figures/fig_res_13_learning_curves",
    "Figure_S7": A / "float_group/S100/figures/fig_res_14_accuracy_vs_cost",
    "Figure_S8": A / "float_group/S100/figures/fig_res_05_observed_vs_predicted",
    "Figure_S9": A / "float_group/S100/figures/fig_res_12_seed_stability",
    "Figure_S10": A / "float_group/S100/figures/fig_res_04_taylor_diagram",
    "Figure_S11": A / "float_group/S1050/figures/fig_res_02_critical_difference",
    "Figure_S12": A / "spatial_block/S100/figures/fig_res_02_critical_difference",
    "Figure_S13": A / "float_group/S100/figures/fig_res_15_bootstrap_forest",
    "Figure_S14": A / "float_group/S100/figures/fig_res_06_residual_diagnostics_proposed",
    "Figure_S15": A / "float_group/S1050/figures/fig_res_07_spatial_residual_maps",
    "Figure_S16": RES / "interpretability/S100/fig_shap_beeswarm",
    "Figure_S17": A / "float_group/S100/figures/fig_res_11_dapt_depth_attention",
}
for old in (OUT / "figures").glob("Figure_S*"):
    old.unlink()
for k, v in FIGS.items():
    for ext in ("pdf", "png"):
        shutil.copy(v.with_suffix("." + ext), OUT / "figures" / f"{k}.{ext}")

SETTINGS = [("float_group", "S100", r"$S_{100}$, float-grouped"),
            ("float_group", "S1050", r"$S_{10\text{--}50}$, float-grouped"),
            ("spatial_block", "S100", r"$S_{100}$, spatial-block")]
LABEL = {"ExtraTrees": "ET", "CNN1D": "1D-CNN", "PhyStack-RK[raw-features]": "PhyStack-RK, raw inputs"}
ORDER = ["MLP", "SVR", "CNN1D", "CatBoost", "XGBoost", "LightGBM", "ExtraTrees", "RF", "GPR", "Ridge", "PLSR"]


def fmt(x, nd=4):
    return f"{x:.{nd}f}".replace("-", "$-$")


ALL = ["PhyStack-RK"] + ORDER


def clean(t):
    back = {"1D-CNN": "CNN1D", "ET": "ExtraTrees"}
    t.index = [back.get(i, i).replace(" (proposed)", "") for i in t.index]
    return t.drop(index=[i for i in t.index if "raw" in i])


lines = []
# ------------------------------------------------------------------ Table S2: computational cost
lines += [r"\begin{table}[ht]", r"\centering",
          r"\caption{Mean wall-clock time per outer fold on one NVIDIA L4 GPU ($S_{100}$, float-grouped cross-validation), "
          r"including hyperparameter tuning, and mean fold RMSE. PhyStack-RK reuses hyperparameters tuned for corresponding baselines, so its tuning time is zero; raw-input variant was run for three seeds.}\label{tab:s2}",
          r"\footnotesize", r"\begin{tabular}{lrrrc}", r"\toprule",
          r"Model & Tuning (s) & Fitting (s) & Total (s) & Fold RMSE \\", r"\midrule"]
c = pd.read_csv(A / "float_group/S100/tables/table_computational_cost.csv", index_col=0).sort_values("time_total_s")
for m, r in c.iterrows():
    name = LABEL.get(m, m).replace(" (proposed)", "")
    lines.append(f"{name} & {r.time_tune_s:.1f} & {r.time_fit_s:.1f} & {r.time_total_s:.1f} & {r.fold_RMSE_mean:.4f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ Table S3: secondary scores
perf = {s[:2]: clean(pd.read_csv(A / s[0] / s[1] / "tables/table_main_performance.csv", index_col=0)) for s in SETTINGS}
lines += [r"\begin{table}[ht]", r"\centering",
          r"\caption{Secondary scores of pooled out-of-fold predictions (means over seeds): Kling--Gupta efficiency (KGE), "
          r"Pearson correlation ($r$), Willmott's index of agreement ($d$) and mean bias (predicted minus observed, PSS-78). "
          r"Best KGE, $r$ and $d$ per setting in bold.}\label{tab:s3}",
          r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "cccc" * 3 + "}", r"\toprule",
          " & " + " & ".join(r"\multicolumn{4}{c}{%s}" % s[2] for s in SETTINGS) + r" \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
          "Model" + r" & KGE & $r$ & $d$ & Bias" * 3 + r" \\", r"\midrule"]
for m in ALL:
    cells = []
    for s in SETTINGS:
        t = perf[s[:2]]
        for col in ("KGE_mean", "Pearson_r_mean", "d_Willmott_mean"):
            v = t.loc[m, col]
            cells.append(r"\textbf{%.3f}" % v if abs(v - t[col].max()) < 1e-12 else f"{v:.3f}")
        cells.append(fmt(t.loc[m, "Bias_mean"], 3))
    lines.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ Table S4: cluster bootstrap
lines += [r"\begin{table}[ht]", r"\centering",
          r"\caption{Float-cluster bootstrap of RMSE difference (baseline minus PhyStack-RK; 2000 resamples of floats, "
          r"averaged over seeds) with 95\% percentile intervals. Positive values favour PhyStack-RK.}\label{tab:s4}",
          r"\footnotesize", r"\begin{tabular}{lccc}", r"\toprule",
          r"Baseline & " + " & ".join(s[2] for s in SETTINGS) + r" \\", r"\midrule"]
boot = {s[:2]: pd.read_csv(A / s[0] / s[1] / "tables/table_cluster_bootstrap_deltaRMSE.csv", index_col=0) for s in SETTINGS}
for m in ORDER:
    cells = []
    for s in SETTINGS:
        r = boot[s[:2]].loc[m]
        cells.append(f"{fmt(r.delta_RMSE)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}]")
    lines.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ Table S5: Moran's I of residuals
lines += [r"\begin{table}[ht]", r"\centering",
          r"\caption{Moran's $I$ of seed-averaged out-of-fold residuals (eight-nearest-neighbour weights on "
          r"longitude scaled by the cosine of latitude and latitude; 499 permutations, $p=0.002$ for every model and setting, the smallest attainable value). "
          r"Bold marks the lowest value per setting.}\label{tab:s5}",
          r"\footnotesize", r"\begin{tabular}{lccc}", r"\toprule",
          r"Model & " + " & ".join(s[2] for s in SETTINGS) + r" \\", r"\midrule"]
mor = {s[:2]: clean(pd.read_csv(A / s[0] / s[1] / "tables/table_residual_morans_I.csv", index_col=0)) for s in SETTINGS}
for m in ALL:
    cells = []
    for s in SETTINGS:
        v = mor[s[:2]].loc[m, "I"]
        cells.append((r"\textbf{%s}" % fmt(v, 3)) if abs(v - mor[s[:2]]["I"].min()) < 1e-12 else fmt(v, 3))
    lines.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ Table S6: RMSE by latitude band
ds = pd.read_csv(RES / "dataset_used.csv")
nb = pd.cut(ds.lat, [39.999, 45, 50, 55, 60, 65]).value_counts().sort_index().values
lines += [r"\begin{table}[ht]", r"\centering",
          r"\caption{Pooled out-of-fold RMSE by 5\textdegree\ latitude band for all models (seed-averaged predictions). "
          r"$n$: number of profiles per band. Bold marks best value per band and setting.}\label{tab:s6}",
          r"\footnotesize", r"\begin{tabular}{llccccc}", r"\toprule",
          r"Setting & Model & 40--45\textdegree N & 45--50\textdegree N & 50--55\textdegree N & 55--60\textdegree N & 60--65\textdegree N \\",
          r" & $n$ & " + " & ".join(str(v) for v in nb) + r" \\",
          r"\midrule"]
for s in SETTINGS:
    t = clean(pd.read_csv(A / s[0] / s[1] / "tables/table_rmse_by_latitude_band.csv", index_col=0))
    best = t.min(0)
    for j, m in enumerate(ALL):
        vals = [(r"\textbf{%s}" % fmt(v, 3)) if abs(v - best[c]) < 1e-12 else fmt(v, 3) for c, v in t.loc[m].items()]
        lines.append((s[2] if j == 0 else "") + f" & {LABEL.get(m, m)} & " + " & ".join(vals) + r" \\")
    lines.append(r"\addlinespace")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}", r"\end{table}", ""]

(OUT / "tables_generated.tex").write_text("\n".join(lines), encoding="utf-8")
print("supplementary figures:", len(FIGS), "| tables written to", OUT / "tables_generated.tex")
