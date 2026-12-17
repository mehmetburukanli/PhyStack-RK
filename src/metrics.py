"""Regression and uncertainty metrics used throughout the study."""
from __future__ import annotations

import numpy as np
from scipy import stats


def kge(y, p):
    """Kling-Gupta efficiency (Gupta et al., 2009)."""
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else 0.0
    alpha = np.std(p) / np.std(y)
    beta = np.mean(p) / np.mean(y)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    sse = np.sum(e ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else np.nan
    return {
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "MedAE": float(np.median(np.abs(e))),
        "R2": float(1 - sse / sst) if sst > 0 else np.nan,
        "Bias": float(np.mean(e)),
        "Pearson_r": float(r),
        "KGE": float(kge(y, p)),
        "MaxAE": float(np.max(np.abs(e))),
        # Willmott (1981) index of agreement
        "d_Willmott": float(1 - sse / np.sum((np.abs(p - y.mean()) + np.abs(y - y.mean())) ** 2)),
    }


def interval_metrics(y, lo, hi, alpha=0.05) -> dict:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    # interval (Winkler) score, Gneiting & Raftery (2007)
    ws = width + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return {"PICP": float(cover.mean()), "MPIW": float(width.mean()), "IntervalScore": float(ws.mean())}


def crps_gaussian(y, mu, sigma) -> float:
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    z = (np.asarray(y) - np.asarray(mu)) / sigma
    crps = sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(np.mean(crps))
