"""Deterministic synthetic predictor fields for the offline backend (NOT real data).

Weather noise is keyed by calendar date, so the same date gives the same weather for any point set
or date range. Used by the synthetic backend of every source and by examples/make_dummy_stations.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_VARS = ["t", "d", "u", "v", "p", "a", "l"]
CENTER = (121.0, 14.6)  # Manila, drives a spatial "urban" factor


def _daily(dates: pd.DatetimeIndex, seed: int) -> dict[str, np.ndarray]:
    w = {v: np.empty(len(dates)) for v in _VARS}
    for j, d in enumerate(dates):
        rng = np.random.default_rng([seed, d.toordinal()])
        for v, x in zip(_VARS, rng.standard_normal(len(_VARS))):
            w[v][j] = x
    return w


def latent(points: pd.DataFrame, dates: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """Full-truth fields for every (point, date): t2m_k d2m_k u10 v10 precip_mm aod_true aod_obs lst_c lst_obs."""
    pts = points.astype({"point_id": str}).drop_duplicates("point_id").sort_values("point_id").reset_index(drop=True)
    dates, n, m = pd.DatetimeIndex(dates).normalize(), len(pts), len(dates)
    w, doy = _daily(dates, seed), dates.dayofyear.to_numpy()
    wet = (0.5 + 0.5 * np.sin(2 * np.pi * (doy - 129) / 365))[None, :]           # peaks in August
    sgn = np.cos(2 * np.pi * (doy - 215) / 365)[None, :]                          # +1 habagat, -1 amihan
    urb = np.exp(-((pts.lon.to_numpy() - CENTER[0]) ** 2 + (pts.lat.to_numpy() - CENTER[1]) ** 2) / (2 * 0.06 ** 2))[:, None]
    W = {k: v[None, :] for k, v in w.items()}
    t = 300.0 + 2.0 * np.sin(2 * np.pi * (doy - 30) / 365)[None, :] + 0.7 * W["t"] - 1.2 * wet + 0.5 * urb
    d2m = t - np.maximum(0.5, 9 - 6 * wet - 1.5 * W["d"])
    u, v = 2.0 * sgn + W["u"], 1.5 * sgn + W["v"]
    r = np.maximum(0, W["p"] + 3 * (wet - 0.5) - 0.3)
    precip = 8 * r ** 2 + 0 * urb
    aod = np.clip(0.25 + 0.12 * (1 - wet) + 0.07 * W["a"] + 0.05 * urb - 0.004 * precip, 0.03, 1.5)
    lst = (t - 273.15) + 3 * urb + 1.0 * W["l"] + 1.5 * (1 - wet)
    u_obs = np.stack([np.random.default_rng([seed, 99, d.toordinal()]).random(n) for d in dates], axis=1)
    p_obs = 0.75 - 0.5 * wet - 0.05 * np.minimum(precip, 4)                       # cloud removes more in wet season
    flat = lambda a: np.broadcast_to(a, (n, m)).ravel()  # noqa: E731  (point-major, matches key_frame)
    out = pd.DataFrame({"point_id": np.repeat(pts.point_id.to_numpy(), m), "date": np.tile(dates, n),
                        "t2m_k": flat(t), "d2m_k": flat(d2m), "u10": flat(u), "v10": flat(v),
                        "precip_mm": flat(precip), "aod_true": flat(aod),
                        "aod_obs": flat(np.where(u_obs < p_obs, aod, np.nan)),
                        "lst_c": flat(lst), "lst_obs": flat(np.where(u_obs < p_obs + 0.1, lst, np.nan))})
    return out
