"""4 Features: derived variables, lags, rolling means, calendar terms (pure functions in utils.tables)."""
from __future__ import annotations

import pandas as pd

from src.core.base import Stage, register
from src.utils.io import summarize
from src.utils.tables import add_features, feature_columns


@register("stage", "features")
class Features(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return ["table_aligned"]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return ["table_features"]

    def run(self) -> None:
        fcfg = self.cfg.get("features", {})
        out = add_features(self.store.read("table_aligned"), fcfg, self.log)
        out = out[out["date"] >= pd.Timestamp(self.cfg["period"]["start"])].reset_index(drop=True)  # drop lag padding
        self.log.info("feature columns (%d): %s", len(feature_columns(out, fcfg)), feature_columns(out, fcfg))
        summarize(out, "table_features", self.log)
        self.store.write("table_features", out)
