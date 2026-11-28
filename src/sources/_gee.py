"""Shared Earth Engine helper: init, chunked point sampling, retries. `ee` is imported lazily."""
from __future__ import annotations

import time
from typing import Callable

import pandas as pd

MAX_FEATURES = 4000  # stay under the 5000-element getInfo limit


def init(project: str) -> None:
    import ee
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def _retry(fn: Callable, tries: int = 4, wait: float = 5.0):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait * 2 ** i)


def sample_daily(day_image: Callable, points: pd.DataFrame, dates: pd.DatetimeIndex, bands: list[str],
                 scale: float, project: str, offset_hours: int = 0) -> pd.DataFrame:
    """Sample day_image(t0) at every point for every date.

    t0 is the UTC instant where that date's window starts: date 00:00 UTC + offset_hours.
    Manila day D starts at (D 00:00 UTC) - 8 h, so offset_hours=-8.
    """
    import ee
    init(project)
    frames = []
    for p0 in range(0, len(points), MAX_FEATURES):
        batch = points.iloc[p0:p0 + MAX_FEATURES]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"point_id": str(r.point_id)})
                                   for r in batch.itertuples()])
        step = max(1, MAX_FEATURES // len(batch))
        for i in range(0, len(dates), step):
            chunk = [d.strftime("%Y-%m-%d") for d in dates[i:i + step]]

            def per_day(s):
                s = ee.String(s)
                t0 = ee.Date(s).advance(offset_hours, "hour")
                return (day_image(t0).reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=scale)
                        .map(lambda f: ee.Feature(f).set("date", s)))

            coll = ee.FeatureCollection(ee.List(chunk).map(per_day)).flatten()
            feats = _retry(lambda: coll.select(["point_id", "date", *bands], None, False).getInfo()["features"])
            frames.append(pd.DataFrame([f["properties"] for f in feats]))
    out = pd.concat(frames, ignore_index=True)
    for b in bands:
        if b not in out:
            out[b] = float("nan")
    out["date"] = pd.to_datetime(out["date"])
    return out
