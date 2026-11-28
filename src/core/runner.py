"""Read cfg.stages, validate the artifact chain, run in order. CLI: python -m src.core.runner -c cfg.yaml"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.core.base import Ctx, discover, get
from src.utils import config as cfgmod
from src.utils.io import Store, get_logger, write_manifest


def validate_chain(cfg: dict, stages: list[str], store: Store) -> None:
    """Every artifact a stage needs must be produced earlier in the chain or already on disk."""
    have: set[str] = set()
    problems = []
    for n in stages:
        cls = get("stage", n)
        problems += [f"stage '{n}' needs '{a}'" for a in cls.needs(cfg) if a not in have and not store.exists(a)]
        have |= set(cls.provides(cfg))
    if problems:
        raise RuntimeError("broken stage chain:\n  " + "\n  ".join(problems))


def run(cfg: dict, only: list[str] | None = None, force: bool = False) -> Store:
    discover()
    store = Store(Path(cfg["paths"]["root"]) / cfg["experiment"], cfg["paths"].get("table_format", "parquet"))
    log = get_logger(store.root / "run.log")
    stages = [s for s in cfg["stages"] if only is None or s in only]
    validate_chain(cfg, stages, store)
    ctx, timings = Ctx(cfg, store, log, force), {}
    log.info("experiment=%s seed=%s stages=%s", cfg["experiment"], cfg["seed"], stages)
    for n in stages:
        t0 = time.perf_counter()
        cls = get("stage", n)
        cls(ctx).run()
        absent = [a for a in cls.provides(cfg) if not store.exists(a)]
        if absent:
            raise RuntimeError(f"stage '{n}' did not write its declared artifacts: {absent}")
        timings[n] = time.perf_counter() - t0
        log.info("stage %-15s done in %.1fs", n, timings[n])
    write_manifest(store, cfg, timings)
    return store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true", help="ignore extract cache")
    a = ap.parse_args()
    run(cfgmod.load(a.config), a.only, a.force)


if __name__ == "__main__":
    main()
