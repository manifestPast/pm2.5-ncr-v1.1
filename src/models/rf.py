from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.base import Model, register


@register("model", "rf")
class RF(Model):
    def __init__(self, seed: int, **params) -> None:
        super().__init__(seed, **params)
        from sklearn.ensemble import RandomForestRegressor   # handles NaN natively (sklearn >= 1.4)
        self._m = RandomForestRegressor(**{"n_jobs": 1, **params}, random_state=seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RF":
        self._m.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._m.predict(X)
