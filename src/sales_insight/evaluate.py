"""Backtest every model on the same untouched window and keep the numbers.

Split: the last `horizon` days are never used for fitting. Models are trained on
everything before that window and scored on it, day by day, in calendar order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import DataError, load_daily
from .features import build_supervised, time_split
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

    train_mask, test_mask = time_split(days, horizon)

    x_train, y_train = features[train_mask], target[train_mask]
    x_test = features[test_mask]
    days_test = days[test_mask].reset_index(drop=True)

    # Join the actuals onto the test days instead of trusting two separate filters to
    # keep the same order: one dropped row would shift every prediction by a day and
    # change the reported error without any test failing.
    test_frame = pd.DataFrame({"Day": days_test}).merge(
        frame[["Day", "Revenue", "Orders", "Units"]], on="Day", how="left", validate="one_to_one"
    )
    if test_frame["Revenue"].isna().any():
        missing = [str(day.date()) for day in test_frame.loc[test_frame["Revenue"].isna(), "Day"]]
        raise DataError(f"no actual revenue for test day(s): {', '.join(missing[:5])}")
    actual = test_frame["Revenue"].to_numpy()

    history = frame.set_index("Day")["Revenue"]
    results: list[ModelResult] = []
    predictions: dict[str, np.ndarray] = {}

    for model in all_models():
        if isinstance(model, SeasonalNaive):
            model.fit(history)
            predicted = model.predict(days_test)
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
