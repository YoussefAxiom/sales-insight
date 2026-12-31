from __future__ import annotations

import math

import numpy as np

from sales_insight.metrics import all_metrics, mae, mape, rmse, smape


def test_mae_and_rmse_on_known_numbers():
    actual = np.array([100.0, 200.0, 300.0])
    predicted = np.array([110.0, 180.0, 300.0])

    assert mae(actual, predicted) == 10.0
    assert round(rmse(actual, predicted), 4) == round(math.sqrt((100 + 400 + 0) / 3), 4)


def test_mape_ignores_closed_days():
    actual = np.array([0.0, 100.0, 200.0])
    predicted = np.array([50.0, 110.0, 180.0])

    assert round(mape(actual, predicted), 2) == 10.0


def test_smape_is_bounded():
    actual = np.array([100.0, 0.0])
    predicted = np.array([0.0, 100.0])

    assert smape(actual, predicted) == 200.0


def test_all_metrics_returns_rounded_values():
    metrics = all_metrics(np.array([100.0, 200.0]), np.array([90.0, 220.0]))

    assert set(metrics) == {"mae", "rmse", "mape", "smape"}
    assert all(isinstance(value, float) for value in metrics.values())
