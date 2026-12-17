"""Eleven benchmark models with Optuna search spaces, plus the shared data bundle."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .data import TCOLS
from .features import SPATIAL_COLS, build_features, kriging_coords, profile_tensor

warnings.filterwarnings("ignore")

MODEL_LABELS = {
    "Ridge": "Ridge", "PLSR": "PLSR", "SVR": "SVR", "GPR": "GPR", "RF": "RF", "ExtraTrees": "ET",
    "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost", "MLP": "MLP", "CNN1D": "1D-CNN",
    "PhyStack-RK": "PhyStack-RK (proposed)",
}
BASELINES = ["Ridge", "PLSR", "SVR", "GPR", "RF", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost", "MLP", "CNN1D"]
PROPOSED = "PhyStack-RK"


class DataBundle:
    """All model inputs for the n profiles; models index it with integer arrays."""

    def __init__(self, df: pd.DataFrame, feature_set: str = "full"):
        self.df = df
        self.feature_set = feature_set
        self.Xdf = build_features(df, feature_set)
        self.feature_names = list(self.Xdf.columns)
        self.X = self.Xdf.values.astype(float)
        self.seq = profile_tensor(df)
        self.coords = kriging_coords(df)
        self.st01 = df[SPATIAL_COLS].values.astype(float)
        non_raw = [c for c in self.feature_names if c not in TCOLS]
        self.X_scalar = self.Xdf[non_raw].values.astype(float)  # physics + space-time (for sequence nets)
        self.groups = None

    def tab_for(self, arch: str):
        return self.X if arch == "mlp" else self.X_scalar


class SkModel:
    """Adapter that lets scikit-learn style estimators consume a DataBundle."""

    def __init__(self, est):
        self.est = est

    def fit(self, D, idx, y):
        self.est.fit(D.X[idx], y)
        return self

    def predict(self, D, idx):
        return np.ravel(self.est.predict(D.X[idx]))


def _xgb_device(cfg):
    from .utils import has_cuda

    return "cuda" if (cfg.get("use_gpu", True) and has_cuda()) else "cpu"


# --------------------------------------------------------------------------- builders
def build_model(name: str, params: dict, seed: int, cfg: dict):
    p = dict(params)
    nj = cfg.get("n_jobs", -1)
    if name == "Ridge":
        return SkModel(make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1.0))))
    if name == "PLSR":
        return SkModel(make_pipeline(StandardScaler(), PLSRegression(n_components=int(p.get("n_components", 8)), scale=False)))
    if name == "SVR":
        return SkModel(make_pipeline(StandardScaler(), SVR(C=p.get("C", 10.0), epsilon=p.get("epsilon", 0.01),
                                                         gamma=p.get("gamma", "scale"))))
    if name == "GPR":
        n_pc = int(p.get("n_pc", 12))
        kern = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(n_pc) * 3.0, (1e-2, 1e3), nu=2.5) + \
            WhiteKernel(0.05, (1e-6, 1.0))
        gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=int(p.get("restarts", 2)),
                                      random_state=seed)
        return SkModel(make_pipeline(StandardScaler(), PCA(n_pc, random_state=seed), StandardScaler(), gp))
    if name == "RF":
        return SkModel(RandomForestRegressor(n_estimators=int(p.get("n_estimators", 500)),
                                             max_features=p.get("max_features", 0.5),
                                             min_samples_leaf=int(p.get("min_samples_leaf", 1)),
                                             max_depth=p.get("max_depth", None), n_jobs=nj, random_state=seed))
    if name == "ExtraTrees":
        return SkModel(ExtraTreesRegressor(n_estimators=int(p.get("n_estimators", 500)),
                                           max_features=p.get("max_features", 0.7),
                                           min_samples_leaf=int(p.get("min_samples_leaf", 1)),
                                           max_depth=p.get("max_depth", None), n_jobs=nj, random_state=seed))
    if name == "XGBoost":
        import xgboost as xgb

        return SkModel(xgb.XGBRegressor(n_estimators=int(p.get("n_estimators", 600)), learning_rate=p.get("learning_rate", 0.03),
                                        max_depth=int(p.get("max_depth", 5)), subsample=p.get("subsample", 0.8),
                                        colsample_bytree=p.get("colsample_bytree", 0.7),
                                        min_child_weight=p.get("min_child_weight", 1.0), reg_lambda=p.get("reg_lambda", 1.0),
                                        reg_alpha=p.get("reg_alpha", 0.0), tree_method="hist", device=_xgb_device(cfg),
                                        random_state=seed, n_jobs=nj, verbosity=0))
    if name == "LightGBM":
        import lightgbm as lgb

        return SkModel(lgb.LGBMRegressor(n_estimators=int(p.get("n_estimators", 600)), learning_rate=p.get("learning_rate", 0.03),
                                         num_leaves=int(p.get("num_leaves", 15)), min_child_samples=int(p.get("min_child_samples", 10)),
                                         subsample=p.get("subsample", 0.8), subsample_freq=1,
                                         colsample_bytree=p.get("colsample_bytree", 0.7), reg_lambda=p.get("reg_lambda", 0.0),
                                         random_state=seed, n_jobs=nj, verbose=-1))
    if name == "CatBoost":
        import catboost as cb

        return SkModel(cb.CatBoostRegressor(iterations=int(p.get("iterations", 1000)), learning_rate=p.get("learning_rate", 0.03),
                                            depth=int(p.get("depth", 6)), l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
                                            random_strength=p.get("random_strength", 1.0),
                                            bagging_temperature=p.get("bagging_temperature", 1.0),
                                            random_seed=seed, verbose=0, thread_count=nj if nj > 0 else -1,
                                            allow_writing_files=False))
    if name in ("MLP", "CNN1D", "DAPT"):
        from .nets import TorchRegressor
        from .utils import torch_device

        arch = {"MLP": "mlp", "CNN1D": "cnn1d", "DAPT": "dapt"}[name]
        nn_cfg = cfg.get("nn", {})
        return TorchRegressor(arch, p, seed=seed, device=torch_device() if cfg.get("use_gpu", True) else "cpu",
                              max_epochs=nn_cfg.get("max_epochs", 400), patience=nn_cfg.get("patience", 50),
                              batch_size=nn_cfg.get("batch_size", 64), hetero=(name == "DAPT"))
    raise ValueError(name)


# --------------------------------------------------------------------------- search spaces
def search_space(name: str, trial) -> dict:
    s = trial
    if name == "Ridge":
        return {"alpha": s.suggest_float("alpha", 1e-4, 1e3, log=True)}
    if name == "PLSR":
        return {"n_components": s.suggest_int("n_components", 2, 30)}
    if name == "SVR":
        return {"C": s.suggest_float("C", 1e-1, 1e3, log=True), "epsilon": s.suggest_float("epsilon", 1e-3, 0.1, log=True),
                "gamma": s.suggest_float("gamma", 1e-4, 1e-1, log=True)}
    if name in ("RF", "ExtraTrees"):
        return {"max_features": s.suggest_float("max_features", 0.1, 1.0),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 8),
                "max_depth": s.suggest_categorical("max_depth", [None, 8, 16, 32]),
                "n_estimators": 400}
    if name == "XGBoost":
        return {"n_estimators": s.suggest_int("n_estimators", 200, 1200, step=100),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": s.suggest_int("max_depth", 2, 8), "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": s.suggest_float("min_child_weight", 1.0, 10.0, log=True),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "reg_alpha": s.suggest_float("reg_alpha", 1e-4, 1.0, log=True)}
    if name == "LightGBM":
        return {"n_estimators": s.suggest_int("n_estimators", 200, 1200, step=100),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": s.suggest_int("num_leaves", 4, 64, log=True),
                "min_child_samples": s.suggest_int("min_child_samples", 5, 40),
                "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "CatBoost":
        return {"iterations": s.suggest_int("iterations", 300, 1200, step=100),
                "learning_rate": s.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "depth": s.suggest_int("depth", 3, 7), "l2_leaf_reg": s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                "random_strength": s.suggest_float("random_strength", 0.1, 5.0, log=True),
                "bagging_temperature": s.suggest_float("bagging_temperature", 0.0, 1.0)}
    if name == "MLP":
        return {"hidden": s.suggest_categorical("hidden", [64, 128, 256]), "n_layers": s.suggest_int("n_layers", 1, 4),
                "dropout": s.suggest_float("dropout", 0.0, 0.3), "lr": s.suggest_float("lr", 3e-4, 5e-3, log=True),
                "weight_decay": s.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    if name == "CNN1D":
        return {"channels": s.suggest_categorical("channels", [16, 32, 64]), "kernel": s.suggest_categorical("kernel", [3, 5, 7]),
                "dropout": s.suggest_float("dropout", 0.0, 0.3), "lr": s.suggest_float("lr", 3e-4, 5e-3, log=True),
                "weight_decay": s.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    return {}


def is_tunable(name: str) -> bool:
    return name not in ("GPR",)  # GPR hyper-parameters are fitted by marginal likelihood


def is_nn(name: str) -> bool:
    return name in ("MLP", "CNN1D", "DAPT")
