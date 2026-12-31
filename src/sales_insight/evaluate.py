"""Backtest every model on the same untouched window and keep the numbers.

Split: the last `horizon` days are never used for fitting. Models are trained on
everything before that window and scored on it, day by day, in calendar order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import load_daily
from .features import build_supervised
from .metrics import all_metrics
from .models import SeasonalNaive, all_models


@dataclass
class ModelResult:
    name: str
    metrics: dict[str, float]


@dataclass
class Evaluation:
    horizon_days: int
    train_days: int
    test_days: int
    results: list[ModelResult]
    test_frame: pd.DataFrame
    predictions: dict[str, np.ndarray]
    actual: np.ndarray

    @property
    def best(self) -> ModelResult:
        return min(self.results, key=lambda result: result.metrics["mae"])

    def to_dict(self) -> dict:
        return {
            "horizon_days": self.horizon_days,
            "train_days": self.train_days,
            "test_days": self.test_days,
            "best_model": self.best.name,
            "models": [{"name": r.name, **r.metrics} for r in self.results],
        }


def evaluate(path, horizon: int = 28) -> Evaluation:
    frame = load_daily(path)
    features, target, days = build_supervised(frame)

    window_start = days.max() - pd.Timedelta(days=horizon - 1)
    train_mask = days < window_start
    test_mask = days >= window_start

    x_train, y_train = features[train_mask], target[train_mask]
    x_test, days_test = features[test_mask], days[test_mask]
    test_frame = frame[frame["Day"] >= window_start].reset_index(drop=True)
    actual = test_frame["Revenue"].to_numpy()

    history = frame.set_index("Day")["Revenue"]
    results: list[ModelResult] = []
    predictions: dict[str, np.ndarray] = {}

    for model in all_models():
        if isinstance(model, SeasonalNaive):
            model.fit(history)
            predicted = model.predict(days_test.reset_index(drop=True))
        else:
            model.fit(x_train, y_train)
            predicted = model.predict(x_test)

        predicted = np.clip(np.asarray(predicted, dtype=float), 0, None)
        predictions[model.name] = predicted
        results.append(ModelResult(model.name, all_metrics(actual, predicted)))

    return Evaluation(
        horizon_days=horizon,
        train_days=int(train_mask.sum()),
        test_days=int(test_mask.sum()),
        results=sorted(results, key=lambda result: result.metrics["mae"]),
        test_frame=test_frame,
        predictions=predictions,
        actual=actual,
    )
