"""Write a DUMMY hourly DENR-EMB-style CSV whose PM2.5 is driven by the synthetic predictor fields.
Only for exercising the pipeline until real data arrives. Never report results from it as real."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.utils.synth import latent


def make(out: str, n_stations: int = 14, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    pts = pd.DataFrame({"point_id": [f"ST{i:02d}" for i in range(n_stations)],
                        "lon": rng.uniform(120.97, 121.10, n_stations), "lat": rng.uniform(14.45, 14.76, n_stations)})
    dates = pd.date_range("2019-01-01", "2019-12-31", freq="D")
    f = latent(pts, dates)
    speed = np.hypot(f.u10, f.v10)
    eff = dict(zip(pts.point_id, rng.normal(0, 3, n_stations)))
    f["daily"] = np.clip(8 + 55 * f.aod_true - 1.2 * speed - 0.3 * f.precip_mm + 0.6 * (f.t2m_k - 299)
                         + f.point_id.map(eff) + rng.normal(0, 3, len(f)), 2, None)
    start = {p: pd.Timestamp("2019-01-01") for p in pts.point_id}
    start[pts.point_id[0]] = pd.Timestamp("2019-09-01")          # one short-record (supplementary) station
    f = f[f.date >= f.point_id.map(start)]
    f = f.merge(pts, on="point_id")
    hours = pd.DataFrame({"h": np.arange(24)})
    h = f[["point_id", "date", "daily", "lon", "lat"]].merge(hours, how="cross")
    h["pm25"] = h.daily * (1 + 0.25 * np.sin(2 * np.pi * (h.h - 6) / 24)) + rng.normal(0, 2, len(h))
    h["datetime"] = h.date + pd.to_timedelta(h.h, unit="h")
    h.loc[rng.random(len(h)) < 0.04, "pm25"] = np.nan                         # random hourly gaps
    bad = (h.point_id == pts.point_id[1]) & (rng.random(len(h)) < 0.5)        # one gappy station
    h.loc[bad, "pm25"] = np.nan
    h.rename(columns={"point_id": "station", "lon": "longitude", "lat": "latitude"})[
        ["station", "longitude", "latitude", "datetime", "pm25"]].to_csv(out, index=False)
    print(f"wrote {out}: {len(h)} hourly rows, {n_stations} stations")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/dummy_denr_emb.csv")
    make(ap.parse_args().out)
