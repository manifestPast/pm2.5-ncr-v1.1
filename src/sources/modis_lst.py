"""MODIS Terra daytime land surface temperature, 1 km (demo of 'add a source = one file + one config entry')."""
from __future__ import annotations

import pandas as pd

from src.core.base import KEYS, Source, register
from src.sources import _gee
from src.utils import synth


@register("source", "modis_lst")
class MODISLST(Source):
    columns = ("lst_c",)

    def _gee(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        import ee

        def day(t0):
            ic = ee.ImageCollection("MODIS/061/MOD11A1").filterDate(t0, t0.advance(1, "day"))
            return ic.select("LST_Day_1km").mean().multiply(0.02).subtract(273.15).rename("lst_c")

        return _gee.sample_daily(day, points, dates, ["lst_c"], 1000, self.gee["project"])

    def _synthetic(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        return synth.latent(points, dates, self.params.get("synth_seed", 0)).rename(columns={"lst_obs": "lst_c"})[[*KEYS, "lst_c"]]
