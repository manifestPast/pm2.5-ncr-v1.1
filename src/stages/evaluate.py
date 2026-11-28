"""6 Evaluate: R2 / RMSE / MAE / bias per station and pooled, per model and scheme; random-vs-LOSO gap."""
from __future__ import annotations

import pandas as pd

from src.core.base import Stage, register
from src.validation import metrics


def score(oof: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **metrics(g["y_true"], g["y_pred"])}
            for k, g in oof.groupby(keys, sort=True)]
    return pd.DataFrame(rows)


@register("stage", "evaluate")
class Evaluate(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return ["oof_predictions", "stations_meta"]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return ["metrics_station", "metrics_pooled", "metrics_gap"]

    def run(self) -> None:
        oof = self.store.read("oof_predictions")
        by_st = score(oof, ["model", "scheme", "point_id"]).merge(
            self.store.read("stations_meta")[["point_id", "supplementary"]], on="point_id", how="left")
        pooled = score(oof, ["model", "scheme"])
        gap = pooled.pivot(index="model", columns="scheme", values="r2")
        if {"random", "loso"} <= set(gap.columns):
            gap["random_minus_loso"] = gap["random"] - gap["loso"]
        self.log.info("pooled metrics:\n%s", pooled.round(3).to_string(index=False))
        self.log.info("R2 by validation scheme (random-vs-LOSO gap):\n%s", gap.round(3).to_string())
        self.store.write("metrics_station", by_st)
        self.store.write("metrics_pooled", pooled)
        self.store.write("metrics_gap", gap.reset_index())
        pooled.to_csv(self.store.path("metrics_pooled", "csv"), index=False)
