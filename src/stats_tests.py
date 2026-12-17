"""Statistical comparison of learners (Demsar, 2006; Benavoli et al., 2016; Nadeau & Bengio, 2003)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def cliffs_label(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def friedman_nemenyi(score_wide: pd.DataFrame):
    """score_wide: rows = blocks (seed x fold), columns = models, values = loss (lower is better)."""
    S = score_wide.dropna()
    k, N = S.shape[1], S.shape[0]
    ranks = S.rank(axis=1, method="average")
    avg_rank = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[S[c].values for c in S.columns])
    # Iman-Davenport correction
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) != chi2 else np.inf
    p_ff = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (N - 1))
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    # Kendall's W effect size
    W = chi2 / (N * (k - 1))
    try:
        import scikit_posthocs as sp

        nem = sp.posthoc_nemenyi_friedman(S.values)
        nem.index = nem.columns = S.columns
    except Exception:
        nem = None
    return {"chi2": float(chi2), "p": float(p), "iman_davenport_F": float(ff), "p_ID": float(p_ff),
            "kendall_W": float(W), "CD": float(cd), "N_blocks": int(N), "k": int(k), "avg_rank": avg_rank,
            "nemenyi": nem}


def corrected_resampled_ttest(diff, n_train, n_test):
    """Nadeau & Bengio (2003) corrected repeated k-fold t-test on paired score differences."""
    d = np.asarray(diff, float)
    J = len(d)
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = mean / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(t), float(p)


def pairwise_vs_reference(score_wide: pd.DataFrame, ref: str, n_train: float, n_test: float):
    """Proposed (ref) vs each competitor on paired block losses."""
    S = score_wide.dropna()
    rows = []
    for c in S.columns:
        if c == ref:
            continue
        a, b = S[ref].values, S[c].values
        d = b - a  # >0 means ref better
        try:
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            pw = float(w.pvalue)
            # matched-pairs rank-biserial correlation
            nz = d[d != 0]
            r = stats.rankdata(np.abs(nz))
            rbc = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum() if len(nz) else 0.0
        except ValueError:
            pw, rbc = 1.0, 0.0
        t, pt = corrected_resampled_ttest(d, n_train, n_test)
        cd_ = cliffs_delta(b, a)
        rows.append({"competitor": c, "mean_loss_ref": a.mean(), "mean_loss_comp": b.mean(),
                     "mean_diff": d.mean(), "rel_improvement_%": 100 * d.mean() / b.mean(),
                     "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
                     "wilcoxon_p": pw, "rank_biserial": rbc, "cliffs_delta": cd_, "cliffs_mag": cliffs_label(cd_),
                     "NB_t": t, "NB_p": pt})
    df = pd.DataFrame(rows)
    if len(df):
        df["wilcoxon_p_holm"] = holm(df["wilcoxon_p"].values)
        df["NB_p_holm"] = holm(df["NB_p"].values)
        df["significant_0.05"] = (df["wilcoxon_p_holm"] < 0.05) & (df["NB_p_holm"] < 0.05)
    return df


def cluster_bootstrap_delta(y, pred_ref, pred_comp, clusters, n_boot=2000, seed=0):
    """Float-level (cluster) bootstrap CI for RMSE(comp) - RMSE(ref).

    y, preds: arrays (n_seeds, n) or (n,). The statistic is averaged over seeds.
    """
    y = np.atleast_2d(y)
    pr, pc = np.atleast_2d(pred_ref), np.atleast_2d(pred_comp)
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uc))]
    rng = np.random.RandomState(seed)

    def stat(ix):
        er = np.sqrt(np.mean((pr[:, ix] - y[:, ix]) ** 2, 1))
        ec = np.sqrt(np.mean((pc[:, ix] - y[:, ix]) ** 2, 1))
        return float(np.mean(ec - er))

    full = stat(np.arange(y.shape[1]))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, len(uc), len(uc))
        ix = np.concatenate([members[i] for i in pick])
        boots[b] = stat(ix)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_one = float(np.mean(boots <= 0))
    return {"delta_RMSE": full, "ci_low": float(lo), "ci_high": float(hi), "p_boot(delta<=0)": p_one}


def knn_weights(coords, k=8):
    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    _, nn = tree.query(coords, k + 1)
    n = len(coords)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, nn[i, 1:]] = 1.0 / k
    return W


def morans_i(x, W, n_perm=999, seed=0):
    x = np.asarray(x, float)
    z = x - x.mean()
    s0 = W.sum()
    n = len(x)
    I = n / s0 * (z @ W @ z) / (z @ z)
    rng = np.random.RandomState(seed)
    perm = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        perm[b] = n / s0 * (zp @ W @ zp) / (zp @ zp)
    p = (np.sum(perm >= I) + 1) / (n_perm + 1)
    return {"I": float(I), "E[I]": -1.0 / (n - 1), "z": float((I - perm.mean()) / perm.std()), "p_perm": float(p)}


def taylor_stats(y, p):
    return {"std_ref": float(np.std(y)), "std": float(np.std(p)), "corr": float(np.corrcoef(y, p)[0, 1]),
            "crmsd": float(np.sqrt(np.mean(((p - p.mean()) - (y - y.mean())) ** 2)))}


def descriptive(x):
    x = np.asarray(x, float)
    sh = stats.shapiro(x) if len(x) <= 5000 else (np.nan, np.nan)
    da = stats.normaltest(x)
    return {"n": len(x), "mean": x.mean(), "std": x.std(ddof=1), "min": x.min(), "Q1": np.percentile(x, 25),
            "median": np.median(x), "Q3": np.percentile(x, 75), "max": x.max(), "IQR": np.subtract(*np.percentile(x, [75, 25])),
            "CV_%": 100 * x.std(ddof=1) / abs(x.mean()) if x.mean() != 0 else np.nan,
            "skewness": stats.skew(x), "kurtosis": stats.kurtosis(x),
            "shapiro_W": sh[0], "shapiro_p": sh[1], "dagostino_K2": da[0], "dagostino_p": da[1]}


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean() if n else np.nan
    if n < 2:
        return m, np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, m - h, m + h
