"""5 Train: every model on every fold of every scheme (out-of-fold predictions), plus once on all data."""
from __future__ import annotations

import pandas as pd

from src.core.base import Stage, get, register
from src.utils.tables import feature_columns
from src.validation import make_folds


@register("stage", "train")
class Train(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return ["table_features"]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return ["oof_predictions", *[f"model_{m}" for m in cfg["models"]]]

    def run(self) -> None:
        seed, fcfg = self.cfg["seed"], self.cfg.get("features", {})
        df = self.store.read("table_features")
        df = df[df["pm25"].notna()].reset_index(drop=True)
        cols, y = feature_columns(df, fcfg), df["pm25"].to_numpy()
        X = df[cols]
        folds = make_folds(df, self.cfg["validation"], seed)       # built ONCE: all models share them
        self.log.info("training rows=%d features=%d schemes=%s", len(df), len(cols), {k: len(v) for k, v in folds.items()})
        parts = []
        for mname, params in self.cfg["models"].items():
            cls = get("model", mname)
            for scheme, fl in folds.items():
                for fid, tr, te in fl:
                    pred = cls(seed, **(params or {})).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
                    parts.append(pd.DataFrame({"model": mname, "scheme": scheme, "fold": fid, "row_id": te,
                                               "point_id": df["point_id"].to_numpy()[te],
                                               "date": df["date"].to_numpy()[te], "y_true": y[te], "y_pred": pred}))
            self.store.save_obj(f"model_{mname}", {"model": cls(seed, **(params or {})).fit(X, y), "features": cols})
            self.log.info("model %-6s trained on %d folds + full fit", mname, sum(len(v) for v in folds.values()))
        self.store.write("oof_predictions", pd.concat(parts, ignore_index=True))
