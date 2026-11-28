"""2 Extract: run every source in cfg.sources at the station points. Cached by (source, params, period, points)."""
from __future__ import annotations

import pandas as pd

from src.core.base import Stage, build_source, register
from src.utils.io import summarize
from src.utils.tables import pad_days


def padded_start(cfg: dict) -> pd.Timestamp:
    return pd.Timestamp(cfg["period"]["start"]) - pd.Timedelta(days=pad_days(cfg.get("features", {})))


@register("stage", "extract")
class Extract(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return ["stations_meta"]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return [f"src_{n}" for n in cfg["sources"]]

    def run(self) -> None:
        pts = self.store.read("stations_meta")[["point_id", "lon", "lat"]]
        start, end = padded_start(self.cfg), pd.Timestamp(self.cfg["period"]["end"])
        for name in self.cfg["sources"]:
            meta = {"params": self.cfg["sources"][name], "backend": self.cfg.get("backend"),
                    "start": str(start), "end": str(end), "points": pts.round(6).to_dict("list")}
            art = f"src_{name}"
            if not self.ctx.force and self.store.is_fresh(art, meta):
                self.log.info("[%s] cache hit, skipped", name)
                continue
            df = build_source(self.cfg, name).extract(pts, start, end)
            summarize(df, art, self.log)
            self.store.write(art, df, meta)
