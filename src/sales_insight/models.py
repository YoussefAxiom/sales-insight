"""Forecasters, from the dumbest useful baseline to gradient boosting.

The evaluation is one-day-ahead: on the morning of day *t* the shop knows every
actual up to *t-1*, so a forecast for *t* may use lags and rolling means that end
at *t-1*. Nothing here looks at the day it is predicting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


@dataclass
class SeasonalNaive:
    """Predict the same weekday from the previous week. The bar every model must clear."""

    name: str = "seasonal naive (t-7)"
    history: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    def fit(self, history: pd.Series) -> "SeasonalNaive":
        self.history = history.sort_index()
        return self

    def predict(self, days: pd.Series) -> np.ndarray:
        fallback = float(self.history.mean()) if len(self.history) else 0.0
        return np.array([float(self.history.get(day - pd.Timedelta(days=7), fallback)) for day in days])


@dataclass
class SklearnForecaster:
    model: object
    name: str

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "SklearnForecaster":
        self.model.fit(features, target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(features), 0, None)


def linear_regression() -> SklearnForecaster:
    return SklearnForecaster(Ridge(alpha=1.0, random_state=42), "ridge regression")


def gradient_boosting() -> SklearnForecaster:
    return SklearnForecaster(
        HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=5,
            l2_regularization=1.0,
            random_state=42,
        ),
        "gradient boosting",
    )


def all_models() -> list[object]:
    return [SeasonalNaive(), linear_regression(), gradient_boosting()]
