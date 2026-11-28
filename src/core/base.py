"""Contracts (Source / Stage / Model) and the registry. Every component depends on this file only."""
from __future__ import annotations

import importlib
import logging
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.utils.io import Store

KEYS: list[str] = ["point_id", "date"]
_REG: dict[str, dict[str, type]] = {"source": {}, "stage": {}, "model": {}}


# ---------------------------------------------------------------- registry
def register(kind: str, name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        if name in _REG[kind]:
            raise ValueError(f"{kind} '{name}' registered twice")
        cls.name = name  # type: ignore[attr-defined]
        _REG[kind][name] = cls
        return cls
    return deco


def get(kind: str, name: str) -> type:
    try:
        return _REG[kind][name]
    except KeyError:
        raise KeyError(f"unknown {kind} '{name}'; registered: {sorted(_REG[kind])}") from None


def discover(packages: tuple[str, ...] = ("src.sources", "src.stages", "src.models")) -> None:
    """Import every module in the component folders so their @register decorators run."""
    for pkg in packages:
        mod = importlib.import_module(pkg)
        for info in pkgutil.iter_modules(mod.__path__):
            importlib.import_module(f"{pkg}.{info.name}")


# ---------------------------------------------------------------- helpers
def key_frame(points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Every (point_id, date) pair, sorted by point then date. The shared row skeleton."""
    pts = points[["point_id"]].astype({"point_id": str}).drop_duplicates().sort_values("point_id")
    out = pts.merge(pd.DataFrame({"date": pd.DatetimeIndex(dates).normalize()}), how="cross")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- contracts
class Source(ABC):
    """A predictor layer. Returns one row per (point_id, date); never reads another source."""
    name: ClassVar[str]
    columns: ClassVar[tuple[str, ...]]          # value columns this source adds

    def __init__(self, params: dict, backend: str, gee: dict) -> None:
        self.params, self.backend, self.gee = params, backend, gee

    @abstractmethod
    def _gee(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame: ...

    @abstractmethod
    def _synthetic(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame: ...

    def extract(self, points: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
        """points: [point_id, lon, lat]. Returns the full (point x date) grid, NaN where no data."""
        dates = pd.date_range(start, end, freq="D")
        pts = points.astype({"point_id": str})
        raw = self._synthetic(pts, dates) if self.backend == "synthetic" else self._gee(pts, dates)
        missing = [c for c in (*KEYS, *self.columns) if c not in raw.columns]
        if missing:
            raise ValueError(f"source '{self.name}' did not return columns {missing}")
        raw = raw[[*KEYS, *self.columns]].astype({"point_id": str})
        raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
        if raw.duplicated(KEYS).any():
            raise ValueError(f"source '{self.name}' returned duplicate (point_id, date) rows")
        return key_frame(pts, dates).merge(raw, on=KEYS, how="left", validate="1:1")


@dataclass
class Ctx:
    cfg: dict
    store: "Store"
    log: logging.Logger
    force: bool = False


class Stage(ABC):
    """A pipeline step. Talks to other stages only through artifacts in ctx.store."""
    name: ClassVar[str]

    def __init__(self, ctx: Ctx) -> None:
        self.ctx, self.cfg, self.store, self.log = ctx, ctx.cfg, ctx.store, ctx.log

    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return []

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        return []

    @abstractmethod
    def run(self) -> None: ...


class Model(ABC):
    """fit / predict on a DataFrame of identical features. Own NaN handling is the model's job."""
    name: ClassVar[str]

    def __init__(self, seed: int, **params: Any) -> None:
        self.seed, self.params = seed, params

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Model": ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


def build_source(cfg: dict, name: str) -> Source:
    params = dict(cfg["sources"][name] or {})
    backend = params.pop("backend", cfg.get("backend", "gee"))
    return get("source", name)(params, backend, cfg.get("gee", {}))
