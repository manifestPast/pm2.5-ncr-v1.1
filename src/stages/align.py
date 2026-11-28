"""3 Align: the ONLY place sources are joined. Station-day table with row-count checks and AOD coverage."""
from __future__ import annotations

import pandas as pd

from src.core.base import KEYS, Stage, key_frame, register
from src.stages.extract import padded_start
from src.utils.io import summarize
from src.utils.tables import join_sources


@register("stage", "align")
class Align(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return ["stations_daily", "stations_meta", *[f"src_{n}" for n in cfg["sources"]]]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return ["table_aligned", "coverage_report"]

    def run(self) -> None:
        daily, meta = self.store.read("stations_daily"), self.store.read("stations_meta")
        if daily.duplicated(KEYS).any():
            raise ValueError("duplicate station-date records in stations_daily")
        dates = pd.date_range(padded_start(self.cfg), self.cfg["period"]["end"], freq="D")
        base = key_frame(meta, dates).merge(daily[[*KEYS, "pm25"]], on=KEYS, how="left", validate="1:1")
        if base["pm25"].notna().sum() != len(daily):
            raise RuntimeError("PM2.5 rows lost while building the key grid")
        base = base.merge(meta[["point_id", "lon", "lat", "supplementary"]], on="point_id", how="left", validate="m:1")
        self.log.info("key grid: %d rows (%d stations x %d days), %d with PM2.5",
                      len(base), meta.shape[0], len(dates), len(daily))
        out = join_sources(base, {n: self.store.read(f"src_{n}") for n in self.cfg["sources"]}, self.log)

        obs = out[out["pm25"].notna()]   # coverage where it matters: days with a PM2.5 label
        val = [c for n in self.cfg["sources"] for c in self.store.read(f"src_{n}").columns if c not in KEYS]
        cov = pd.DataFrame({"column": val, "coverage_at_labelled_days": [obs[c].notna().mean() for c in val]})
        self.log.info("coverage at labelled station-days:\n%s", cov.to_string(index=False))
        summarize(out, "table_aligned", self.log)
        self.store.write("table_aligned", out)
        self.store.write("coverage_report", cov)
