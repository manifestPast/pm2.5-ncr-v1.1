"""1 Clean: DENR-EMB hourly files -> daily PM2.5 on the Manila local day, plus a station inventory."""
from __future__ import annotations

import pandas as pd

from src.core.base import Stage, register
from src.utils.io import summarize


def local_date(t: pd.Series, is_utc: bool) -> pd.Series:
    """Manila calendar date of each timestamp (timestamps are Manila local unless is_utc)."""
    t = pd.to_datetime(t)
    if is_utc:
        t = t.dt.tz_localize("UTC").dt.tz_convert("Asia/Manila").dt.tz_localize(None)
    return t.dt.normalize()


@register("stage", "clean_stations")
class CleanStations(Stage):
    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return ["stations_daily", "stations_meta"]

    def run(self) -> None:
        c, cols = self.cfg["stations"], self.cfg["stations"]["columns"]
        raw = pd.read_csv(self.cfg["paths"]["raw_stations"], usecols=list(cols.values()))
        raw = raw.rename(columns={v: k for k, v in cols.items()})
        raw["point_id"] = raw["point_id"].astype(str)
        raw["pm25"] = pd.to_numeric(raw["pm25"], errors="coerce")
        raw["time"] = pd.to_datetime(raw["time"])
        n0 = len(raw)
        raw = raw.drop_duplicates(["point_id", "time"])
        raw = raw[raw["pm25"].between(0, c.get("max_valid", 1000))]
        self.log.info("hourly rows: %d raw, %d after duplicate/invalid removal", n0, len(raw))
        raw["date"] = local_date(raw["time"], c.get("time_is_utc", False))
        p = self.cfg["period"]
        raw = raw[(raw["date"] >= pd.Timestamp(p["start"])) & (raw["date"] <= pd.Timestamp(p["end"]))]

        daily = raw.groupby(["point_id", "date"], as_index=False).agg(pm25=("pm25", "mean"), n_hours=("pm25", "size"))
        daily = daily[daily["n_hours"] >= c.get("min_valid_hours", 18)].reset_index(drop=True)

        meta = daily.groupby("point_id").agg(n_days=("date", "size"), first_date=("date", "min"),
                                            last_date=("date", "max")).reset_index()
        meta["span_months"] = (meta["last_date"] - meta["first_date"]).dt.days / 30.44
        meta["supplementary"] = meta["span_months"] < c.get("supplementary_months", 6)
        meta = meta.merge(raw.groupby("point_id")[["lon", "lat"]].median().reset_index(), on="point_id")
        self.log.info("stations: %d (%d supplementary); samples per station:\n%s", len(meta),
                      int(meta["supplementary"].sum()), meta[["point_id", "n_days", "supplementary"]].to_string(index=False))
        summarize(daily, "stations_daily", self.log)
        self.store.write("stations_daily", daily)
        self.store.write("stations_meta", meta)
