"""Training stage: nested, multi-seed cross-validation with unit-level checkpointing (resume)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .cv import inner_splits, make_groups, seeded_group_kfold
from .metrics import regression_metrics, interval_metrics, crps_gaussian
from .models import BASELINES, PROPOSED, DataBundle, build_model, is_nn, is_tunable, search_space
from .proposed import PhyStackRK
from .utils import atomic_write_json, is_valid_json, read_json, set_seed

ABLATION_RAW = "PhyStack-RK[raw-features]"


def unit_path(out_dir, scheme, target, seed, fold, model) -> Path:
    safe = model.replace("/", "_").replace("[", "_").replace("]", "")
    return Path(out_dir) / "runs" / scheme / target / f"seed_{seed}" / f"fold_{fold}" / f"{safe}.json"


# --------------------------------------------------------------------------- tuning
def tune(name, D, idx, y, seed, cfg, logger=None):
    tcfg = cfg.get("tuning", {})
    n_trials = int(tcfg.get("n_trials_nn" if is_nn(name) else "n_trials", 20))
    n_trials = int((tcfg.get("per_model") or {}).get(name, n_trials))
    if not is_tunable(name) or n_trials <= 0:
        return {}, None, 0
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    splits = inner_splits(D.groups[idx], int(tcfg.get("inner_folds", 3)), seed)

    def objective(trial):
        params = search_space(name, trial)
        sse, n = 0.0, 0
        for k, (tr, te) in enumerate(splits):
            m = build_model(name, params, seed, cfg).fit(D, idx[tr], y[tr])
            p = m.predict(D, idx[te])
            sse += float(np.sum((p - y[te]) ** 2))
            n += len(te)
            trial.report(np.sqrt(sse / n), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return np.sqrt(sse / n)

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(8, max(1, n_trials // 3)))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, catch=(Exception,))
    best = search_space(name, optuna.trial.FixedTrial(study.best_params))
    return best, float(study.best_value), n_trials


# --------------------------------------------------------------------------- one unit
def _base_params_from_runs(out_dir, scheme, target, seed, fold, bases):
    bp = {}
    for b in bases:
        if b == "DAPT":
            continue
        p = unit_path(out_dir, scheme, target, seed, fold, b)
        if p.exists() and is_valid_json(p):
            bp[b] = read_json(p).get("params", {})
    return bp


def run_unit(model, D, y, tr, te, scheme, target, seed, fold, cfg, out_dir, logger):
    set_seed(seed)
    rec = {"model": model, "scheme": scheme, "target": target, "seed": seed, "fold": fold,
           "n_train": int(len(tr)), "n_test": int(len(te)), "feature_set": D.feature_set}
    t0 = time.perf_counter()
    if model in (PROPOSED, ABLATION_RAW):
        bases = cfg.get("proposed", {}).get("bases", ["DAPT", "SVR", "CatBoost", "MLP", "CNN1D"])
        bp = _base_params_from_runs(out_dir, scheme, target, seed, fold, bases)
        for b in bases:  # tune a base only if its baseline run is unavailable
            if b != "DAPT" and b not in bp and cfg.get("proposed", {}).get("tune_missing_bases", True):
                bp[b], _, _ = tune(b, D, tr, y[tr], seed, cfg)
        params = {"base_params": bp}
        t_tune = time.perf_counter() - t0
        m = PhyStackRK(cfg, seed, base_params=bp, alpha=cfg.get("alpha", 0.05)).fit(D, tr, y[tr])
        t_fit = time.perf_counter() - t0 - t_tune
        t1 = time.perf_counter()
        out = m.predict_full(D, te)
        t_pred = time.perf_counter() - t1
        pred = out["pred"]
        rec["extra"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items() if k != "pred"}
        rec["info"] = m.info()
        rec["interval"] = interval_metrics(y[te], out["lo"], out["hi"], cfg.get("alpha", 0.05))
        rec["interval_abs"] = interval_metrics(y[te], out["lo_abs"], out["hi_abs"], cfg.get("alpha", 0.05))
        rec["crps"] = crps_gaussian(y[te], pred, out["sigma"])
        # empirical coverage for a range of nominal levels (calibration curve)
        cal = {}
        for nominal, qn in m.q_levels.items():
            cal[str(nominal)] = float(np.mean(np.abs(y[te] - pred) <= qn * out["scale"]))
        rec["calibration"] = cal
        dapt = m.fitted[m.bases.index("DAPT")] if "DAPT" in m.bases else None
        if dapt is not None:
            rec["nn_history"] = dapt.history
            rec["best_epoch"] = dapt.best_epoch
    else:
        params, inner_best, n_trials = tune(model, D, tr, y[tr], seed, cfg, logger)
        t_tune = time.perf_counter() - t0
        m = build_model(model, params, seed, cfg).fit(D, tr, y[tr])
        t_fit = time.perf_counter() - t0 - t_tune
        t1 = time.perf_counter()
        pred = m.predict(D, te)
        t_pred = time.perf_counter() - t1
        rec["inner_cv_rmse"] = inner_best
        rec["n_trials"] = n_trials
        if is_nn(model):
            rec["nn_history"] = m.history
            rec["best_epoch"] = m.best_epoch
    rec["params"] = params
    rec["time_tune_s"] = t_tune
    rec["time_fit_s"] = t_fit
    rec["time_predict_s"] = t_pred
    rec["metrics"] = regression_metrics(y[te], pred)
    rec["sample_id"] = D.df["sample_id"].values[te].tolist()
    rec["y_true"] = y[te].tolist()
    rec["y_pred"] = np.asarray(pred).tolist()
    return rec


# --------------------------------------------------------------------------- stage driver
def model_list(cfg, scheme=None, seed=None):
    models = [m for m in cfg.get("models", BASELINES) if m in BASELINES]
    models.append(PROPOSED)
    pc = cfg.get("proposed", {})
    ok_scheme = scheme is None or scheme in pc.get("raw_feature_ablation_schemes", [scheme])
    ok_seed = seed is None or seed in pc.get("raw_feature_ablation_seeds", [seed])
    if pc.get("raw_feature_ablation", True) and ok_scheme and ok_seed:
        models.append(ABLATION_RAW)
    return models


def run_training(df, cfg, out_dir, logger):
    bundles = {"full": DataBundle(df, "full")}
    models = model_list(cfg)
    if ABLATION_RAW in models:
        bundles["raw"] = DataBundle(df, "raw")
    n_splits = int(cfg.get("outer_folds", 5))
    schemes = cfg.get("cv_schemes", ["float_group"])
    todo, done = 0, 0
    plan = []
    for scheme in schemes:
        sc = cfg.get("scheme_overrides", {}).get(scheme, {})
        seeds = sc.get("seeds", cfg.get("seeds", [42]))
        targets = sc.get("targets", cfg.get("targets", ["S100", "S1050"]))
        for target in targets:
            for seed in seeds:
                for fold in range(n_splits):
                    for model in model_list(cfg, scheme, seed):
                        plan.append((scheme, target, seed, fold, model))
    for item in plan:
        p = unit_path(out_dir, *item)
        if p.exists() and is_valid_json(p):
            done += 1
        else:
            todo += 1
    logger.info(f"Training plan: {len(plan)} units | already done: {done} | remaining: {todo}")
    k = 0
    for scheme, target, seed, fold, model in plan:
        p = unit_path(out_dir, scheme, target, seed, fold, model)
        if p.exists() and is_valid_json(p):
            continue
        D = bundles["raw" if model == ABLATION_RAW else "full"]
        D.groups = make_groups(df, scheme, cfg.get("block_deg", 5.0))
        splits = seeded_group_kfold(D.groups, n_splits, seed)
        tr, te = splits[fold]
        y = df[target].values.astype(float)
        k += 1
        t0 = time.perf_counter()
        try:
            rec = run_unit(model, D, y, tr, te, scheme, target, seed, fold, cfg, out_dir, logger)
        except Exception as exc:  # keep going; failed units are retried on the next launch
            logger.exception(f"FAILED {scheme}/{target}/seed{seed}/fold{fold}/{model}: {exc}")
            continue
        atomic_write_json(rec, p)
        logger.info(f"[{done + k}/{len(plan)}] {scheme} | {target} | seed {seed} | fold {fold} | {model:<26s} "
                    f"RMSE={rec['metrics']['RMSE']:.4f} R2={rec['metrics']['R2']:.4f} ({time.perf_counter() - t0:.1f}s)")
    logger.info("Training stage finished.")
