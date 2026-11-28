"""1 km target grid in a projected CRS. Row-major cell order, point_ids zero-padded so sort order == raster order."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_grid(gcfg: dict) -> tuple[pd.DataFrame, dict]:
    from pyproj import Transformer
    fwd = Transformer.from_crs("EPSG:4326", gcfg["crs"], always_xy=True)
    inv = Transformer.from_crs(gcfg["crs"], "EPSG:4326", always_xy=True)
    res = float(gcfg["res_m"])
    lon0, lat0, lon1, lat1 = gcfg["bbox"]
    xs, ys = fwd.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0, x1 = np.floor(min(xs) / res) * res, np.ceil(max(xs) / res) * res
    y0, y1 = np.floor(min(ys) / res) * res, np.ceil(max(ys) / res) * res
    ncol, nrow = int((x1 - x0) / res), int((y1 - y0) / res)
    X, Y = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * res, y1 - (np.arange(nrow) + 0.5) * res)
    lon, lat = inv.transform(X.ravel(), Y.ravel())
    pts = pd.DataFrame({"point_id": [f"c{i:07d}" for i in range(nrow * ncol)], "lon": lon, "lat": lat})
    return pts, {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "res": res, "nrow": nrow, "ncol": ncol, "crs": gcfg["crs"]}
