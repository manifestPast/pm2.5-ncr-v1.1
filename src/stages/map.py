"""8 Map: same feature stack at every 1 km cell for chosen dates, predict, write GeoTIFF + PNG per model/date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.base import Stage, build_source, key_frame, register
from src.utils.grid import make_grid
from src.utils.tables import add_features, join_sources, pad_days

NODATA = -9999.0


@register("stage", "map")
class Map(Stage):
    @classmethod
    def needs(cls, cfg: dict) -> list[str]:
        return [f"model_{cfg['map']['model']}", "stations_meta"]

    @classmethod
    def provides(cls, cfg: dict) -> list[str]:
        m = cfg["map"]
        return [f"map_{m['model']}_{pd.Timestamp(d):%Y-%m-%d}" for d in m["dates"]]

    def run(self) -> None:
        mc, fcfg = self.cfg["map"], self.cfg.get("features", {})
        saved = self.store.load_obj(f"model_{mc['model']}")
        model, cols = saved["model"], saved["features"]
        pts, g = make_grid(self.cfg["grid"])
        stations = self.store.read("stations_meta")
        self.log.info("grid %d x %d = %d cells", g["nrow"], g["ncol"], len(pts))
        for d in mc["dates"]:
            day = pd.Timestamp(d)
            dates = pd.date_range(day - pd.Timedelta(days=pad_days(fcfg)), day, freq="D")
            frames = {n: build_source(self.cfg, n).extract(pts, dates[0], day) for n in self.cfg["sources"]}
            tab = join_sources(key_frame(pts, dates).merge(pts, on="point_id"), frames, self.log)
            feat = add_features(tab, fcfg, self.log)
            feat = feat[feat["date"] == day].set_index("point_id").reindex(pts["point_id"])
            absent = [c for c in cols if c not in feat]
            if absent:
                raise ValueError(f"model was trained with features {absent} that this config does not produce")
            arr = np.asarray(model.predict(feat[cols])).reshape(g["nrow"], g["ncol"])
            self._write(arr, g, stations, f"map_{mc['model']}_{day:%Y-%m-%d}", day)

    def _write(self, arr: np.ndarray, g: dict, stations: pd.DataFrame, name: str, day: pd.Timestamp) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import rasterio
        from pyproj import Transformer
        from rasterio.transform import from_origin
        with rasterio.open(self.store.path(name, "tif"), "w", driver="GTiff", height=g["nrow"], width=g["ncol"],
                           count=1, dtype="float32", crs=g["crs"], transform=from_origin(g["x0"], g["y1"], g["res"], g["res"]),
                           nodata=NODATA) as dst:
            dst.write(np.nan_to_num(arr, nan=NODATA).astype("float32"), 1)
        sx, sy = Transformer.from_crs("EPSG:4326", g["crs"], always_xy=True).transform(stations["lon"].values, stations["lat"].values)
        fig, ax = plt.subplots(figsize=(5, 7))
        im = ax.imshow(arr, extent=(g["x0"], g["x1"], g["y0"], g["y1"]), cmap="viridis")
        ax.scatter(sx, sy, c="white", edgecolors="k", s=28, label="stations")
        ax.set(title=f"{self.cfg.get('label', '')}\nPM2.5 {day:%Y-%m-%d} ({self.cfg['map']['model']})", xticks=[], yticks=[])
        fig.colorbar(im, ax=ax, label="PM2.5 (ug/m3)", shrink=0.7)
        ax.legend(loc="lower left")
        fig.savefig(self.store.path(name, "png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
