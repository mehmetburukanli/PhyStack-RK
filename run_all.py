#!/usr/bin/env python
"""Single entry point.  Every stage is resumable: re-running the same command continues where it stopped.

    python run_all.py --config config.yaml                 # eda + train + analyze + interpret
    python run_all.py --stage train                        # only training (resume)
    python run_all.py --stage analyze                      # rebuild tables/figures from finished units
    python run_all.py --preset quick --out results_quick   # fast end-to-end check
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import load_profiles, resolve_data  # noqa: E402
from src.utils import atomic_write_json, environment_info, get_logger  # noqa: E402


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--preset", default=None, help="quick | full")
    ap.add_argument("--stage", default="all", choices=["all", "eda", "train", "analyze", "interpret"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force-eda", action="store_true")
    a = ap.parse_args()

    with open(a.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    presets = cfg.pop("presets", {}) or {}
    if a.preset:
        cfg = deep_update(cfg, presets[a.preset])
    if a.data:
        cfg["data_path"] = a.data
    if a.out:
        cfg["out_dir"] = a.out
    data_path = Path(cfg["data_path"])
    if not data_path.is_absolute():
        data_path = (Path(a.config).resolve().parent / data_path).resolve()
    out_dir = Path(cfg["out_dir"])
    if not out_dir.is_absolute():
        out_dir = (Path(a.config).resolve().parent / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(str(out_dir / "logs" / "run.log"))
    logger.info("=" * 78)
    logger.info(f"Start stage='{a.stage}' preset={a.preset} out={out_dir}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / "logs").mkdir(exist_ok=True)
    with open(out_dir / "logs" / f"config_used_{stamp}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    atomic_write_json(environment_info(), out_dir / "logs" / f"environment_{stamp}.json")
    logger.info(f"Environment: {environment_info()}")

    csv = resolve_data(str(data_path), str(out_dir))
    df = load_profiles(csv)
    logger.info(f"Data: {csv} -> {len(df)} profiles, {df.platform.nunique()} floats")
    df.to_csv(out_dir / "dataset_used.csv", index=False)

    if a.stage in ("all", "eda"):
        marker = out_dir / "eda" / "_DONE"
        if marker.exists() and not a.force_eda and a.stage == "all":
            logger.info("EDA already done (use --force-eda to redo).")
        else:
            from src.eda import run_eda

            run_eda(df, csv, out_dir, cfg, logger)
            marker.write_text(stamp)
    if a.stage in ("all", "train"):
        from src.runner import run_training

        run_training(df, cfg, out_dir, logger)
    if a.stage in ("all", "analyze"):
        from src.analysis import run_analysis

        run_analysis(df, cfg, out_dir, logger)
    if a.stage in ("all", "interpret"):
        from src.interpret import run_interpret

        run_interpret(df, cfg, out_dir, logger)
    logger.info("Done.")


if __name__ == "__main__":
    main()
