"""ERA5-Land hourly -> daily on the MANILA day (window starts at 16:00 UTC the day before)."""
from __future__ import annotations

import pandas as pd

from src.core.base import KEYS, Source, register
from src.sources import _gee
from src.utils import synth


@register("source", "era5land")
class ERA5Land(Source):
    columns = ("t2m_k", "d2m_k", "u10", "v10", "precip_mm")

    def _gee(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        import ee
        off = int(self.params.get("day_start_utc_offset_hours", -8))   # -8 = Manila day, 0 = UTC day
        resample = self.params.get("resample", "bilinear")

        def day(t0):
            h = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate(t0, t0.advance(24, "hour"))
            h = h.map(lambda im: im.resample(resample))
            mean = h.select(["temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m",
                             "v_component_of_wind_10m"]).mean().rename(list(self.columns[:4]))
            # *_hourly bands are already de-accumulated (verify the band name on first run)
            rain = h.select("total_precipitation_hourly").sum().multiply(1000).rename("precip_mm")
            return mean.addBands(rain)

        return _gee.sample_daily(day, points, dates, list(self.columns), 11132, self.gee["project"], off)

    def _synthetic(self, points: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        # synthetic fields are generated per Manila date, so the day offset has no meaning here
        return synth.latent(points, dates, self.params.get("synth_seed", 0))[[*KEYS, *self.columns]]
