import logging

import numpy as np
import pandas as pd

from src.core.base import KEYS, Model, Source, Stage, discover, get, key_frame
from src.stages.clean_stations import local_date
from src.utils.tables import add_features, join_sources, pad_days, rh_magnus
from src.validation import blocked_folds, loso_folds, metrics, random_folds

LOG = logging.getLogger("t")


def test_registry_contracts():
    discover()
    for kind, base, names in [("source", Source, ["era5land", "maiac", "modis_lst"]),
                              ("model", Model, ["xgb", "rf", "ridge"]),
                              ("stage", Stage, ["clean_stations", "extract", "align", "features", "train", "evaluate", "map"])]:
        for n in names:
            assert issubclass(get(kind, n), base)


def test_rh_magnus():
    assert abs(rh_magnus(25.0, 25.0) - 100) < 1e-9
    assert abs(float(rh_magnus(25.0, 15.0)) - 53.8) < 1.0


def test_timezone_shift():
    t = pd.Series(pd.to_datetime(["2019-01-04 15:59", "2019-01-04 16:00"]))
    assert list(local_date(t, True)) == [pd.Timestamp("2019-01-04"), pd.Timestamp("2019-01-05")]
    assert list(local_date(t, False)) == [pd.Timestamp("2019-01-04")] * 2


def test_source_returns_full_grid_with_nan_gaps():
    discover()
    pts = pd.DataFrame({"point_id": ["a", "b"], "lon": [121.0, 121.05], "lat": [14.6, 14.5]})
    df = get("source", "maiac")({}, "synthetic", {}).extract(pts, "2019-01-01", "2019-01-31")
    assert len(df) == 2 * 31 and not df.duplicated(KEYS).any() and df["aod"].isna().any()


def test_join_rowcount_and_collision():
    pts = pd.DataFrame({"point_id": ["a"], "lon": [0.0], "lat": [0.0]})
    base = key_frame(pts, pd.date_range("2019-01-01", periods=3))
    good = base.assign(x=1.0)
    assert len(join_sources(base, {"s": good}, LOG)) == 3
    try:
        join_sources(base.assign(x=0), {"s": good}, LOG)
        raise AssertionError("collision not caught")
    except ValueError:
        pass


def test_lags_are_date_aware():
    pts = pd.DataFrame({"point_id": ["a", "b"]})
    d = key_frame(pts, pd.date_range("2019-01-01", periods=4)).assign(precip_mm=[1, 2, 3, 4, 10, 20, 30, 40])
    f = add_features(d, {"lags": {"cols": ["precip_mm"], "days": [1]}, "rolling": {"precip_mm": 2}, "calendar": False}, LOG)
    assert f.loc[f.point_id == "b", "precip_mm_lag1"].tolist()[1:] == [10, 20, 30]
    assert np.isnan(f.loc[f.point_id == "b", "precip_mm_lag1"].iloc[0])      # no leakage across stations
    assert pad_days({"lags": {"days": [1]}, "rolling": {"precip_mm": 3}}) == 2


def test_folds_are_disjoint():
    pid = np.array(list("aabbcc")); dt = pd.date_range("2019-01-01", periods=6).to_numpy("datetime64[D]")
    for folds in (loso_folds(pid), blocked_folds(dt, 3, 1), random_folds(6, 3, 0)):
        for _, tr, te in folds:
            assert not set(tr) & set(te)


def test_metrics():
    m = metrics(np.array([1.0, 2, 3]), np.array([2.0, 3, 4]))
    assert m["bias"] == 1.0 and m["rmse"] == 1.0 and m["mae"] == 1.0
