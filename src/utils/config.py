"""Load and validate the experiment YAML."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REQUIRED = ("experiment", "seed", "paths", "period", "stages", "sources", "models", "validation")


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def validate(cfg: dict) -> dict:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config is missing sections: {missing}")
    if not cfg["sources"] or not cfg["models"]:
        raise ValueError("config needs at least one source and one model")
    if len(set(cfg["stages"])) != len(cfg["stages"]):
        raise ValueError("duplicate stage in cfg.stages")
    if pd.Timestamp(cfg["period"]["start"]) > pd.Timestamp(cfg["period"]["end"]):
        raise ValueError("period.start is after period.end")
    if cfg.get("backend", "gee") not in {"gee", "synthetic"}:
        raise ValueError("backend must be 'gee' or 'synthetic'")
    return cfg


def load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate(yaml.safe_load(f))
