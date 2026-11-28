"""Artifact store: named files per experiment, cache freshness, logging, run manifest."""
from __future__ import annotations

import json
import logging
import pickle
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import digest


class Store:
    def __init__(self, root: str | Path, fmt: str = "parquet") -> None:
        if fmt not in {"parquet", "pickle"}:
            raise ValueError("table_format must be 'parquet' or 'pickle'")
        self.root, self.fmt = Path(root), fmt
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str, ext: str | None = None) -> Path:
        return self.root / f"{name}.{ext or ('parquet' if self.fmt == 'parquet' else 'pkl')}"

    def exists(self, name: str) -> bool:
        return any(not p.name.endswith(".meta.json") for p in self.root.glob(f"{name}.*"))

    def write(self, name: str, df: pd.DataFrame, meta: dict | None = None) -> Path:
        p = self.path(name)
        df.to_parquet(p, index=False) if self.fmt == "parquet" else df.to_pickle(p)
        if meta is not None:
            self.path(name, "meta.json").write_text(json.dumps({"digest": digest(meta)}))
        return p

    def read(self, name: str) -> pd.DataFrame:
        p = self.path(name)
        if not p.exists():
            raise FileNotFoundError(f"artifact '{name}' not found in {self.root}; run the stage that produces it")
        return pd.read_parquet(p) if self.fmt == "parquet" else pd.read_pickle(p)

    def is_fresh(self, name: str, meta: dict) -> bool:
        m = self.path(name, "meta.json")
        return self.path(name).exists() and m.exists() and json.loads(m.read_text())["digest"] == digest(meta)

    def save_obj(self, name: str, obj: Any) -> Path:
        p = self.path(name, "pkl")
        p.write_bytes(pickle.dumps(obj))
        return p

    def load_obj(self, name: str) -> Any:
        p = self.path(name, "pkl")
        if not p.exists():
            raise FileNotFoundError(f"object '{name}' not found in {self.root}")
        return pickle.loads(p.read_bytes())


def get_logger(logfile: Path | None = None) -> logging.Logger:
    log = logging.getLogger("pm25")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), *([logging.FileHandler(logfile)] if logfile else [])):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def summarize(df: pd.DataFrame, name: str, log: logging.Logger) -> None:
    nan = df.isna().mean()
    nan = nan[nan > 0].round(3).to_dict()
    log.info("[%s] rows=%d cols=%d nan_frac=%s", name, len(df), df.shape[1], nan or "none")


def write_manifest(store: Store, cfg: dict, timings: dict[str, float]) -> None:
    def ver(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        commit = None
    m = {"experiment": cfg["experiment"], "config_digest": digest(cfg), "seed": cfg["seed"],
         "git_commit": commit, "python": sys.version.split()[0],
         "packages": {p: ver(p) for p in ("pandas", "numpy", "scikit-learn", "xgboost", "earthengine-api")},
         "stage_seconds": {k: round(v, 2) for k, v in timings.items()},
         "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (store.root / "manifest.json").write_text(json.dumps(m, indent=2))
