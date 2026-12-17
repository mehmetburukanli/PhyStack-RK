"""Leakage-safe resampling: grouped (by float) and spatial-block cross-validation with seeds."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_groups(df: pd.DataFrame, scheme: str, block_deg: float = 5.0) -> np.ndarray:
    if scheme == "float_group":
        # every profile of one Argo float stays in the same fold (no float-level leakage)
        return df["platform"].astype(str).values
    if scheme == "spatial_block":
        # square lon/lat blocks; whole blocks are held out (spatial extrapolation)
        bx = np.floor((df["lon"].values + 60.0) / block_deg).astype(int)
        by = np.floor((df["lat"].values - 40.0) / block_deg).astype(int)
        return np.array([f"{a}_{b}" for a, b in zip(bx, by)])
    raise ValueError(f"Unknown CV scheme: {scheme}")


def seeded_group_kfold(groups: np.ndarray, n_splits: int, seed: int):
    """Group k-fold whose group-to-fold assignment depends on the seed and is size-balanced.

    Groups are shuffled with the seed and then assigned greedily (largest first among ties of a
    random order) to the currently smallest fold.
    """
    groups = np.asarray(groups)
    rng = np.random.RandomState(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    # sort by size descending but keep random order among equal sizes
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_of_group = {}
    sizes = np.zeros(n_splits, dtype=int)
    for gi in order:
        k = int(np.argmin(sizes + rng.uniform(0, 1e-3, n_splits)))
        fold_of_group[uniq[gi]] = k
        sizes[k] += counts[gi]
    fold = np.array([fold_of_group[g] for g in groups])
    splits = []
    for k in range(n_splits):
        te = np.where(fold == k)[0]
        tr = np.where(fold != k)[0]
        splits.append((tr, te))
    return splits


def inner_splits(groups_train: np.ndarray, n_splits: int, seed: int):
    n_groups = len(np.unique(groups_train))
    return seeded_group_kfold(groups_train, min(n_splits, n_groups), seed + 7919)
