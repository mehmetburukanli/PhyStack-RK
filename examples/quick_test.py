#!/usr/bin/env python
"""Quick test of PhyStack-RK: one cross-validation fold on the bundled Argo profiles.

The script fits PhyStack-RK and a tuned Ridge baseline on one outer fold of the float-grouped
cross-validation used in the paper (seed 42, fold 1 of 5) with a reduced training budget, then
checks that the predictions and the 95 % conformal prediction intervals are sensible. It uses
the same code path as the full benchmark (src.runner.run_unit) and runs in a few minutes on a
CPU; no GPU is needed.

    python examples/quick_test.py                  # salinity at 100 dbar (S100), the main target
    python examples/quick_test.py --target S1050   # mean salinity over 10-50 dbar

Outputs, written to examples/output/:
    quick_test_<target>_predictions.csv      one row per test profile: true salinity, predictions,
                                             interval bounds
    quick_test_<target>_<model>.json         run records in the format of results/runs/ (run_all.py)
    quick_test.log                           log of the run

The exit code is 0 when every check passes and 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_all import deep_update  # noqa: E402
from src.cv import make_groups, seeded_group_kfold  # noqa: E402
from src.data import load_profiles  # noqa: E402
from src.models import PROPOSED, DataBundle  # noqa: E402
from src.runner import run_unit  # noqa: E402
from src.utils import atomic_write_json, get_logger, torch_device  # noqa: E402

SEED, FOLD, SCHEME = 42, 0, "float_group"

# Reduced budget: one DAPT member, three inner folds, default base-learner hyperparameters,
# shorter network training and no ablation variants. The full protocol is in config.yaml.
QUICK = {
    "tuning": {"inner_folds": 3, "n_trials": 10, "per_model": {}},
    "nn": {"max_epochs": 60, "patience": 15, "batch_size": 64},
    "proposed": {"dapt_members": 1, "inner_folds": 3, "ablations": False, "tune_missing_bases": False},
}

# Loose acceptance limits for a single fold (the full benchmark gives R2 = 0.96-0.97 and
# 94.6-95.0 % coverage); they catch a broken installation, not small numerical differences.
MIN_R2 = 0.80
PICP_RANGE = (0.85, 1.00)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="S100", choices=["S100", "S1050"])
    ap.add_argument("--data", default=str(ROOT / "data" / "profiles_qc.csv"))
    ap.add_argument("--out", default=str(ROOT / "examples" / "output"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(str(out / "quick_test.log"), name="quick_test")
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.pop("presets", None)
    cfg = deep_update(cfg, QUICK)

    t_start = time.perf_counter()
    df = load_profiles(Path(a.data))
    D = DataBundle(df, "full")
    D.groups = make_groups(df, SCHEME)
    tr, te = seeded_group_kfold(D.groups, int(cfg["outer_folds"]), SEED)[FOLD]
    y = df[a.target].values.astype(float)
    log.info(f"Data: {len(df)} profiles, {df.platform.nunique()} floats, {D.X.shape[1]} input features")
    log.info(f"Target {a.target} | {SCHEME} CV, seed {SEED}, fold {FOLD + 1}/{cfg['outer_folds']}: "
             f"{len(tr)} training / {len(te)} test profiles from unseen floats | device: {torch_device()}")

    recs = {}
    for model in ["Ridge", PROPOSED]:
        log.info(f"Fitting {model} ...")
        t0 = time.perf_counter()
        rec = run_unit(model, D, y, tr, te, SCHEME, a.target, SEED, FOLD, cfg, out, log)
        recs[model] = rec
        atomic_write_json(rec, out / f"quick_test_{a.target}_{model}.json")
        m = rec["metrics"]
        log.info(f"  {model}: RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R2={m['R2']:.4f}  "
                 f"({time.perf_counter() - t0:.0f} s)")

    p = recs[PROPOSED]
    ext, info, iv = p["extra"], p["info"], p["interval"]
    pred, lo, hi = np.asarray(p["y_pred"]), np.asarray(ext["lo"]), np.asarray(ext["hi"])
    table = pd.DataFrame({
        "sample_id": p["sample_id"],
        "platform": df["platform"].values[te],
        "lat": df["lat"].values[te],
        "lon": df["lon"].values[te],
        "time_utc": df["time_utc"].values[te],
        f"{a.target}_true": p["y_true"],
        "PhyStack-RK": pred,
        "PI95_lower": lo,
        "PI95_upper": hi,
        "Ridge": recs["Ridge"]["y_pred"],
    })
    csv_path = out / f"quick_test_{a.target}_predictions.csv"
    table.to_csv(csv_path, index=False, float_format="%.5f")

    w = np.asarray(info["weights"])
    log.info("-" * 72)
    log.info(f"PhyStack-RK stacking weights: " + ", ".join(f"{b}={v:.2f}" for b, v in zip(info["bases"], w)))
    log.info(f"Kriging weight lambda* = {info['rk_lambda']:.2f}")
    log.info(f"95 % conformal intervals: coverage (PICP) = {iv['PICP']:.3f}, mean width (MPIW) = {iv['MPIW']:.4f}")

    checks = [
        ("predictions are finite and one per test profile",
         len(pred) == len(te) and bool(np.all(np.isfinite(pred)))),
        (f"PhyStack-RK R2 >= {MIN_R2}", p["metrics"]["R2"] >= MIN_R2),
        (f"interval coverage within [{PICP_RANGE[0]}, {PICP_RANGE[1]}]", PICP_RANGE[0] <= iv["PICP"] <= PICP_RANGE[1]),
        ("every prediction lies inside its interval", bool(np.all((lo <= pred) & (pred <= hi)))),
        ("stacking weights are non-negative and sum to 1", bool(np.all(w >= 0)) and abs(w.sum() - 1) < 1e-6),
        ("kriging weight lambda* lies in [0, 1]", 0.0 <= info["rk_lambda"] <= 1.0),
    ]
    log.info("-" * 72)
    for name, ok in checks:
        log.info(f"[{'PASS' if ok else 'FAIL'}] {name}")
    n_fail = sum(not ok for _, ok in checks)
    log.info("-" * 72)
    log.info(f"Predictions written to {csv_path}")
    log.info(f"Total time {time.perf_counter() - t_start:.0f} s")
    if n_fail:
        log.error(f"QUICK TEST FAILED: {n_fail} of {len(checks)} checks failed")
        return 1
    log.info(f"QUICK TEST PASSED: all {len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
