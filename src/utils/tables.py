"""Pure table functions shared by align, features and map: joins, derived variables, lags."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.core.base import KEYS

META = {"point_id", "date", "pm25", "lon", "lat", "supplementary", "n_hours"}


def rh_magnus(t_c: pd.Series | np.ndarray, td_c: pd.Series | np.ndarray) -> np.ndarray:
    """Relative humidity (%) from air and dewpoint temperature (deg C), Magnus formula."""
    es = lambda x: 6.112 * np.exp(17.625 * x / (243.04 + x))  # noqa: E731
    return np.clip(100 * es(np.asarray(td_c)) / es(np.asarray(t_c)), 0, 100)


def pad_days(fcfg: dict) -> int:
    lags = fcfg.get("lags", {}).get("days", [])
    rolls = [w - 1 for w in fcfg.get("rolling", {}).values()]
    return int(max([0, *lags, *rolls]))


def join_sources(base: pd.DataFrame, frames: dict[str, pd.DataFrame], log: logging.Logger) -> pd.DataFrame:
    """Left-join each source on (point_id, date). Row count must not change; columns must not collide."""
    out, n0 = base, len(base)
    for name, f in frames.items():
        clash = (set(f.columns) - set(KEYS)) & set(out.columns)
        if clash:
            raise ValueError(f"source '{name}' column names collide with existing columns: {sorted(clash)}")
        out = out.merge(f, on=KEYS, how="left", validate="1:1")
        if len(out) != n0:
            raise RuntimeError(f"join with '{name}' changed row count {n0} -> {len(out)}")
        val = [c for c in f.columns if c not in KEYS]
        log.info("join %-10s rows %d -> %d | non-null: %s", name, n0, len(out),
                 {c: f"{out[c].notna().mean():.1%}" for c in val})
    return out


def add_features(df: pd.DataFrame, fcfg: dict, log: logging.Logger) -> pd.DataFrame:
    """Derived variables, lags, rolling means, calendar terms. Uses only columns that are present."""
    d = df.sort_values(KEYS).reset_index(drop=True)
    g = d.groupby("point_id", sort=False)
    if (g["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("dates must be contiguous per point for lag features (use the full key grid)")
    if {"t2m_k", "d2m_k"} <= set(d):
        d["temp_c"] = d["t2m_k"] - 273.15
        d["rh"] = rh_magnus(d["temp_c"], d["d2m_k"] - 273.15)
        d = d.drop(columns=["t2m_k", "d2m_k"])
    if {"u10", "v10"} <= set(d):
        d["wind_speed"] = np.hypot(d["u10"], d["v10"])
        direction = np.radians((270 - np.degrees(np.arctan2(d["v10"], d["u10"]))) % 360)  # direction wind blows FROM
        d["wind_dir_sin"], d["wind_dir_cos"] = np.sin(direction), np.cos(direction)
        d = d.drop(columns=["u10", "v10"])
    g, new = d.groupby("point_id", sort=False), {}
    lags = fcfg.get("lags", {})
    for col in lags.get("cols", []):
        if col not in d:
            log.warning("lag skipped: column '%s' not present (source removed?)", col)
            continue
        for k in lags["days"]:
            new[f"{col}_lag{k}"] = g[col].shift(k)
    for col, w in fcfg.get("rolling", {}).items():
        if col in d:
            new[f"{col}_roll{w}"] = g[col].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
        else:
            log.warning("rolling skipped: column '%s' not present", col)
    if fcfg.get("calendar", True):
        doy = d["date"].dt.dayofyear
        new["doy_sin"], new["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)


def feature_columns(df: pd.DataFrame, fcfg: dict) -> list[str]:
    skip = META - ({"lon", "lat"} if fcfg.get("use_coords", False) else set())
    cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    ex = fcfg.get("exclude", [])
    return [c for c in cols if not any(e in c for e in ex)]
