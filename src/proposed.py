"""PhyStack-RK: Physics-informed heterogeneous Stacking with adaptive spatio-temporal Residual Kriging.

Pipeline (fitted on an outer-training set only):
 1. Structurally different base learners see the same physics-informed inputs:
      DAPT     - deep ensemble of Depth-Attention Profile Transformers (vertical structure,
                 heteroscedastic head)
      SVR      - RBF kernel machine (smooth global T-S manifold)
      CatBoost - ordered gradient boosting (threshold / interaction effects)
      MLP      - dense network on the descriptor vector
      CNN1D    - convolutional network on the profile (local vertical patterns)
 2. Inner grouped CV produces out-of-fold (OOF) predictions; non-negative least-squares
    super-learner weights (Breiman, 1996; van der Laan et al., 2007) are shrunk towards
    equal weights (gamma = 0.5) to form a convex combination.
 3. Stacking residuals still carry spatial/temporal autocorrelation (water-mass structure).
    A Gaussian process with an anisotropic Matern-3/2 kernel in (x km, y km, t days) plus a nugget
    is fitted to the OOF residuals (regression kriging, Hengl et al., 2007). Its correction is
    shrunk by lambda in [0, 1], selected by inner leave-fold-out kriging, so kriging is used only
    when it improves out-of-sample error.
 4. Locally adaptive split-conformal intervals (normalised by the DAPT aleatoric scale) give
    distribution-free 1-alpha prediction intervals.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .cv import inner_splits
from .models import build_model

DEFAULT_BASES = ["DAPT", "SVR", "CatBoost", "MLP", "CNN1D"]
DEFAULT_DAPT = {"d_model": 48, "n_heads": 4, "n_layers": 2, "dropout": 0.1, "hidden": 96,
                "lr": 2e-3, "weight_decay": 1e-4}


def _nnls_stack(O, y):
    om, ym = O.mean(0), y.mean()
    w, _ = nnls(O - om, y - ym)
    if w.sum() == 0:
        w = np.ones(O.shape[1]) / O.shape[1]
    b = ym - om @ w
    return w, b


def _shrunk_weights(O, y, gamma):
    """Convex meta-weights: NNLS super-learner weights shrunk towards equal weights.

    w = (1 - gamma) * w_NNLS / sum(w_NNLS) + gamma / M.  Shrinkage guards against the noisy
    estimation of combination weights from small inner out-of-fold samples (the "forecast
    combination puzzle", Smith & Wallis 2009; Claeskens et al. 2016).
    """
    w, _ = _nnls_stack(O, y)
    M = O.shape[1]
    return (1 - gamma) * w / w.sum() + gamma / M


def _gp(seed, restarts=2):
    k = ConstantKernel(0.01, (1e-6, 10.0)) * Matern(
        length_scale=[300.0, 300.0, 20.0],
        length_scale_bounds=[(10.0, 1e4), (10.0, 1e4), (0.5, 1e3)], nu=1.5) + WhiteKernel(0.005, (1e-7, 1.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=restarts, random_state=seed)


class ResidualKriger:
    """Adaptive (shrunk) residual kriging with inner leave-fold-out selection of lambda."""

    def __init__(self, seed=0, grid=np.round(np.arange(0, 1.0001, 0.05), 2), restarts=2):
        self.seed, self.grid, self.restarts = seed, grid, restarts

    def fit(self, coords, r, splits):
        self.gp = _gp(self.seed, self.restarts).fit(coords, r)
        kern = self.gp.kernel_
        corr = np.zeros_like(r)
        for tr, te in splits:  # conditional prediction with fixed hyper-parameters
            g = GaussianProcessRegressor(kern, optimizer=None, normalize_y=True).fit(coords[tr], r[tr])
            corr[te] = g.predict(coords[te])
        errs = [np.sqrt(np.mean((r - lam * corr) ** 2)) for lam in self.grid]
        self.lam = float(self.grid[int(np.argmin(errs))])
        self.inner_curve = dict(zip(map(float, self.grid), map(float, errs)))
        self.oof_corr = corr
        return self

    def predict(self, coords):
        return self.lam * self.gp.predict(coords)


class DAPTEnsemble:
    """Deep ensemble of DAPT networks (Lakshminarayanan et al., 2017): mixture mean and variance."""

    def __init__(self, params, seed, cfg, n_members=2):
        self.members = [build_model("DAPT", params, seed + 1000 * j, cfg) for j in range(n_members)]

    def fit(self, D, idx, y):
        from .utils import set_seed

        for j, m in enumerate(self.members):
            set_seed(m.seed)
            m.fit(D, idx, y)
        self.history = self.members[0].history
        self.best_epoch = self.members[0].best_epoch
        return self

    def predict(self, D, idx):
        mus = np.array([m.predict(D, idx) for m in self.members])
        sig = np.array([m.last_sigma for m in self.members])
        mu = mus.mean(0)
        self.last_sigma = np.sqrt(np.maximum((sig ** 2 + mus ** 2).mean(0) - mu ** 2, 1e-12))
        att = [getattr(m, "last_attn", None) for m in self.members]
        self.last_attn = np.mean(att, 0) if all(a is not None for a in att) else None
        return mu


class PhyStackRK:
    name = "PhyStack-RK"

    def __init__(self, cfg, seed, base_params=None, bases=None, alpha=0.05):
        pc = cfg.get("proposed", {})
        self.cfg, self.seed, self.alpha = cfg, seed, alpha
        self.bases = list(bases or pc.get("bases", DEFAULT_BASES))
        self.inner_k = int(pc.get("inner_folds", 5))
        self.base_params = dict(base_params or {})
        self.base_params.setdefault("DAPT", dict(DEFAULT_DAPT, **pc.get("dapt", {})))
        self.ablations = pc.get("ablations", True)
        self.n_members = int(pc.get("dapt_members", 2))
        self.gamma = float(pc.get("meta_shrinkage", 0.5))

    def _make(self, b):
        if b == "DAPT" and self.n_members > 1:
            return DAPTEnsemble(self.base_params["DAPT"], self.seed, self.cfg, self.n_members)
        return build_model(b, self.base_params.get(b, {}), self.seed, self.cfg)

    def fit(self, D, idx, y):
        idx, y = np.asarray(idx), np.asarray(y, float)
        splits = inner_splits(D.groups[idx], self.inner_k, self.seed)
        M = len(self.bases)
        O = np.zeros((len(idx), M))
        sig_oof = np.ones(len(idx))
        for tr, te in splits:
            for j, b in enumerate(self.bases):
                m = self._make(b).fit(D, idx[tr], y[tr])
                O[te, j] = m.predict(D, idx[te])
                if b == "DAPT" and getattr(m, "last_sigma", None) is not None:
                    sig_oof[te] = m.last_sigma
        self.O_oof = O
        # meta-learner and adaptive residual kriging
        self.w, self.b = _shrunk_weights(O, y, self.gamma), 0.0
        stack_oof = O @ self.w
        r = y - stack_oof
        coords = D.coords[idx]
        self.rk = ResidualKriger(self.seed).fit(coords, r, splits)
        e = r - self.rk.lam * self.rk.oof_corr  # final inner-OOF residuals
        # split-conformal calibration (absolute and locally adaptive)
        n = len(e)
        qlev = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_abs = float(np.quantile(np.abs(e), qlev, method="higher"))
        self.sig_floor = float(np.median(sig_oof))
        s = np.sqrt(sig_oof ** 2 + self.sig_floor ** 2)
        self.q_norm = float(np.quantile(np.abs(e) / s, qlev, method="higher"))
        self.q_levels = {}
        for nominal in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
            ql = min(1.0, np.ceil((n + 1) * nominal) / n)
            self.q_levels[nominal] = float(np.quantile(np.abs(e) / s, ql, method="higher"))
        self.inner_rmse = {"stack": float(np.sqrt(np.mean(r ** 2))), "stack_rk": float(np.sqrt(np.mean(e ** 2)))}
        for j, b in enumerate(self.bases):
            self.inner_rmse[b] = float(np.sqrt(np.mean((y - O[:, j]) ** 2)))
        # ablation variants re-use the OOF matrix (no extra base-learner training)
        self.variants = {}
        if self.ablations and M > 1:
            for j, b in enumerate(self.bases):
                keep = [k for k in range(M) if k != j]
                w, bb = _shrunk_weights(O[:, keep], y, self.gamma), 0.0
                rr = y - O[:, keep] @ w
                rk = ResidualKriger(self.seed, restarts=0).fit(coords, rr, splits)
                self.variants[f"w/o {b}"] = (keep, w, bb, rk)
        # refit bases on the whole outer-training set
        self.fitted = [self._make(b).fit(D, idx, y) for b in self.bases]
        return self

    def predict_full(self, D, idx):
        idx = np.asarray(idx)
        P = np.zeros((len(idx), len(self.bases)))
        sig = None
        attn = None
        for j, (b, m) in enumerate(zip(self.bases, self.fitted)):
            P[:, j] = m.predict(D, idx)
            if b == "DAPT":
                sig = getattr(m, "last_sigma", None)
                attn = getattr(m, "last_attn", None)
        coords = D.coords[idx]
        stack = P @ self.w + self.b
        corr = self.rk.predict(coords)
        pred = stack + corr
        s = np.sqrt((sig if sig is not None else np.full(len(idx), self.sig_floor)) ** 2 + self.sig_floor ** 2)
        out = {
            "pred": pred, "stack": stack, "rk_corr": corr,
            "lo_abs": pred - self.q_abs, "hi_abs": pred + self.q_abs,
            "lo": pred - self.q_norm * s, "hi": pred + self.q_norm * s,
            "sigma": self.q_norm * s / 1.959964, "scale": s,
        }
        for j, b in enumerate(self.bases):
            out[f"base_{b}"] = P[:, j]
        for vname, (keep, w, bb, rk) in self.variants.items():
            out[f"abl_{vname}"] = P[:, keep] @ w + bb + rk.predict(coords)
        if attn is not None:
            out["attn_mean"] = attn.mean(0)
        return out

    def predict(self, D, idx):
        return self.predict_full(D, idx)["pred"]

    def info(self):
        return {"bases": self.bases, "weights": self.w.tolist(), "meta_shrinkage": self.gamma,
                "dapt_members": self.n_members,
                "rk_lambda": self.rk.lam, "rk_kernel": str(self.rk.gp.kernel_),
                "q_abs": self.q_abs, "q_norm": self.q_norm, "q_levels": self.q_levels, "inner_rmse": self.inner_rmse,
                "variant_lambdas": {k: v[3].lam for k, v in self.variants.items()},
                "variant_weights": {k: v[1].tolist() for k, v in self.variants.items()}}
