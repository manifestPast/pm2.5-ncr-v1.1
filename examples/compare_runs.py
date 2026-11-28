"""Side-by-side pooled metrics of two experiment runs (the swap demo table)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def compare(root: str, names: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(Path(root) / n / "metrics_pooled.csv").assign(experiment=n) for n in names]
    return pd.concat(frames).pivot_table(index=["scheme", "model"], columns="experiment", values=["r2", "rmse"]).round(3)


if __name__ == "__main__":
    print(compare(sys.argv[1], sys.argv[2:]).to_string())   # e.g. runs exp01 exp02_noaod_ridge
