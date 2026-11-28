from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.base import Model, register


@register("model", "xgb")
class XGB(Model):
    def __init__(self, seed: int, **params) -> None:
        super().__init__(seed, **params)
        from xgboost import XGBRegressor   # lazy: other models work without xgboost installed
        self._m = XGBRegressor(**{"tree_method": "hist", "n_jobs": 1, **params}, random_state=seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XGB":
        self._m.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._m.predict(X)
