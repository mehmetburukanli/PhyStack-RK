"""Physics-informed descriptors of the temperature profile (no salinity is ever used as input).

All descriptors are deterministic functions of a single profile (fixed Legendre basis, no
fitted transforms), therefore they cannot leak information across CV folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.polynomial import legendre as Lg
from scipy.integrate import trapezoid

from .data import PRESSURES, TCOLS

RHO0, CP = 1025.0, 3990.0  # reference density (kg m-3) and heat capacity (J kg-1 K-1)

_t01 = (PRESSURES - 10.0) / 190.0
_WQ = np.full(_t01.size, _t01[1] - _t01[0])
_WQ[[0, -1]] /= 2
LEGENDRE_BASIS = np.column_stack(
    [Lg.legval(2 * _t01 - 1, np.eye(6)[k]) * np.sqrt(2 * k + 1) for k in range(6)]
)

SPATIAL_COLS = ["lat", "lon", "doy"]
SPHERE_COLS = ["sx", "sy", "sz"]


def physics_features(T: np.ndarray) -> pd.DataFrame:
    """T: (n, 39) in-situ temperature on PRESSURES."""
    p = PRESSURES
    out = {}
    # functional (Legendre) scores, as in the dataset article
    scores = (T * _WQ) @ LEGENDRE_BASIS
    for k in range(scores.shape[1]):
        out[f"leg{k}"] = scores[:, k]
    dT = np.gradient(T, p, axis=1)  # degC / dbar
    d2T = np.gradient(dT, p, axis=1)
    out["grad_mean"] = dT.mean(1)
    out["grad_min"] = dT.min(1)  # strongest cooling with depth (thermocline)
    out["thermocline_p"] = p[np.argmin(dT, axis=1)]
    out["grad_max"] = dT.max(1)  # strongest warming with depth (inversion)
    out["curv_abs"] = np.abs(d2T).mean(1)
    inc = np.diff(T, axis=1)
    out["inv_max"] = np.clip(inc, 0, None).max(1)  # largest temperature inversion
    out["inv_count"] = (inc > 0.02).sum(1)
    out["inv_total"] = np.clip(inc, 0, None).sum(1)
    # mixed-layer depth, threshold criterion |T - T10| > 0.2 degC (de Boyer Montegut et al., 2004)
    dev = np.abs(T - T[:, [0]]) > 0.2
    out["mld_t02"] = np.where(dev.any(1), p[np.argmax(dev, axis=1)], p[-1])
    dev5 = np.abs(T - T[:, [0]]) > 0.5
    out["mld_t05"] = np.where(dev5.any(1), p[np.argmax(dev5, axis=1)], p[-1])
    out["strat_10_200"] = T[:, 0] - T[:, -1]
    out["strat_10_100"] = T[:, 0] - T[:, TCOLS.index("T100")]
    out["strat_50_150"] = T[:, TCOLS.index("T50")] - T[:, TCOLS.index("T150")]
    out["T_std"] = T.std(1)
    out["T_max"] = T.max(1)
    out["T_min"] = T.min(1)
    out["p_Tmax"] = p[np.argmax(T, axis=1)]
    # upper-ocean heat content 10-200 dbar (GJ m-2), pressure ~ depth in metres
    out["ohc"] = RHO0 * CP * trapezoid(T, p, axis=1) / 1e9
    return pd.DataFrame(out)


def spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    lat, lon = np.deg2rad(df["lat"].values), np.deg2rad(df["lon"].values)
    return pd.DataFrame(
        {
            "lat": df["lat"].values,
            "lon": df["lon"].values,
            "doy": df["doy"].values,
            "sx": np.cos(lat) * np.cos(lon),
            "sy": np.cos(lat) * np.sin(lon),
            "sz": np.sin(lat),
        }
    )


def build_features(df: pd.DataFrame, feature_set: str = "full") -> pd.DataFrame:
    """feature_set: 'full' (raw T + physics + space-time) or 'raw' (raw T + lat/lon/doy)."""
    T = df[TCOLS].values.astype(float)
    raw = pd.DataFrame(T, columns=TCOLS)
    sp = spatial_features(df)
    if feature_set == "raw":
        return pd.concat([raw, sp[SPATIAL_COLS]], axis=1)
    return pd.concat([raw, physics_features(T), sp], axis=1)


def kriging_coords(df: pd.DataFrame) -> np.ndarray:
    """Local Cartesian coordinates (km) and time (days) for spatio-temporal residual kriging."""
    lat0 = 52.5
    x = df["lon"].values * 111.32 * np.cos(np.deg2rad(lat0))
    y = df["lat"].values * 110.57
    return np.c_[x, y, df["doy"].values]


def profile_tensor(df: pd.DataFrame) -> np.ndarray:
    """(n, 2, 39) channels: temperature and its vertical gradient, for sequence models."""
    T = df[TCOLS].values.astype(float)
    dT = np.gradient(T, PRESSURES, axis=1)
    return np.stack([T, dT], axis=1)
