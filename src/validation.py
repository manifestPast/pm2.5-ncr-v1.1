"""Fold builders and metrics. Pure numpy: no model library is imported here."""
from __future__ import annotations

import numpy as np
import pandas as pd

Fold = tuple[int, np.ndarray, np.ndarray]  # (fold id, train row idx, test row idx)


def loso_folds(point_id: np.ndarray) -> list[Fold]:
    return [(i, np.flatnonzero(point_id != s), np.flatnonzero(point_id == s))
            for i, s in enumerate(np.unique(point_id))]


def blocked_folds(date: np.ndarray, n_blocks: int, gap_days: int = 0) -> list[Fold]:
    """Contiguous time blocks; training rows within gap_days of the test block are purged (lag leakage)."""
    days, gap = np.unique(date), np.timedelta64(gap_days, "D")
    folds = []
    for i, b in enumerate(np.array_split(days, n_blocks)):
        lo, hi = b[0], b[-1]
        folds.append((i, np.flatnonzero((date < lo - gap) | (date > hi + gap)),
                      np.flatnonzero((date >= lo) & (date <= hi))))
    return folds


def random_folds(n: int, k: int, seed: int) -> list[Fold]:
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, k)
    return [(i, np.sort(np.concatenate([p for j, p in enumerate(parts) if j != i])), np.sort(parts[i]))
            for i in range(k)]


def make_folds(df: pd.DataFrame, vcfg: dict, seed: int) -> dict[str, list[Fold]]:
    out: dict[str, list[Fold]] = {}
    if vcfg.get("loso", True):
        out["loso"] = loso_folds(df["point_id"].to_numpy())
    if "blocked" in vcfg:
        b = vcfg["blocked"]
        out["blocked"] = blocked_folds(df["date"].to_numpy("datetime64[D]"), b["n_blocks"], b.get("gap_days", 0))
    if "random" in vcfg:
        out["random"] = random_folds(len(df), vcfg["random"]["n_splits"], seed)
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_tot = float(((y - y.mean()) ** 2).sum()) if len(y) else np.nan
    return {"n": len(y),
            "r2": 1 - float(((y - p) ** 2).sum()) / ss_tot if len(y) > 1 and ss_tot > 0 else np.nan,
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else np.nan,
            "mae": float(np.mean(np.abs(y - p))) if len(y) else np.nan,
            "bias": float(np.mean(p - y)) if len(y) else np.nan}   # mean(pred - obs)
