"""MODIS MAIAC AOD 550 nm, 1 km. Gaps (cloud / QA) stay NaN; coverage is reported in the align stage."""
from __future__ import annotations

import pandas as pd

from src.core.base import KEYS, Source, register
from src.sources import _gee
from src.utils import synth


@register("source", "maiac")
class MAIAC(Source):
    columns = ("aod",)

    def _gee(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        import ee
        best = bool(self.params.get("require_best_qa", True))

        def mask(im):
            qa = im.select("AOD_QA")
            ok = qa.bitwiseAnd(7).eq(1)                                  # cloud mask bits 0-2: clear
            if best:
                ok = ok.And(qa.rightShift(8).bitwiseAnd(15).eq(0))      # AOD QA bits 8-11: best quality
            return im.select("Optical_Depth_055").updateMask(ok).multiply(0.001)

        # Terra/Aqua overpasses (~10-13 PHT) fall inside the Manila day with the same UTC date: no shift needed
        def day(t0):
            return (ee.ImageCollection("MODIS/061/MCD19A2_GRANULES").filterDate(t0, t0.advance(1, "day"))
                    .map(mask).mean().rename("aod"))

        return _gee.sample_daily(day, points, dates, ["aod"], 1000, self.gee["project"])

    def _synthetic(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        return synth.latent(points, dates, self.params.get("synth_seed", 0)).rename(columns={"aod_obs": "aod"})[[*KEYS, "aod"]]
