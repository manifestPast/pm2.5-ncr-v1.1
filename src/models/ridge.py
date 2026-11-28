"""Added for the swap demo: this file + one config entry. No existing file is edited."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.base import Model, register


@register("model", "ridge")
class RidgeModel(Model):
    def __init__(self, seed: int, **params) -> None:
        super().__init__(seed, **params)
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self._m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(**{"alpha": 1.0, **params}))

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RidgeModel":
        self._m.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._m.predict(X)
