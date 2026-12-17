"""Data loading. Accepts the profiles CSV, the dataset folder, or the original (nested) Mendeley zip."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PRESSURES = np.arange(10, 201, 5.0)  # 39 levels, dbar
TCOLS = [f"T{int(p)}" for p in PRESSURES]
TARGETS = ["S100", "S1050"]
PROFILE_CSV = "processed/profiles_qc.csv"


def _find_csv(root: Path) -> Path | None:
    hits = sorted(root.rglob("profiles_qc.csv"))
    return hits[0] if hits else None


def _extract_zip(zpath: Path, out_dir: Path) -> None:
    """Extract the Mendeley archive; it contains a second zip inside."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(name))) as z2:
                    z2.extractall(out_dir)
            else:
                z.extract(name, out_dir)


def resolve_data(data_path: str, work_dir: str) -> Path:
    """Return the path of profiles_qc.csv, extracting archives when needed."""
    p = Path(data_path)
    if p.is_file() and p.suffix.lower() == ".csv":
        return p
    if p.is_file() and p.suffix.lower() == ".zip":
        out = Path(work_dir) / "data_extracted"
        csv = _find_csv(out) if out.exists() else None
        if csv is None:
            _extract_zip(p, out)
            csv = _find_csv(out)
        if csv is None:
            raise FileNotFoundError(f"profiles_qc.csv not found inside {p}")
        return csv
    if p.is_dir():
        csv = _find_csv(p)
        if csv is not None:
            return csv
        zips = sorted(p.rglob("*.zip"))
        for z in zips:
            try:
                return resolve_data(str(z), work_dir)
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"Could not locate the Argo dataset from '{data_path}'.")


def load_profiles(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in TCOLS + TARGETS + ["lat", "lon", "platform", "time_utc", "time_s_since_1970"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=TCOLS + TARGETS + ["lat", "lon"]).reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
    t0 = pd.Timestamp("2023-01-01", tz="UTC").value / 1e9
    df["doy"] = (df["time_s_since_1970"] - t0) / 86400.0 + 1.0
    df["sample_id"] = np.arange(len(df))
    return df
