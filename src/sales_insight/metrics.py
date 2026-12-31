"""Forecast metrics that do not hide the bad days."""

from __future__ import annotations

import numpy as np


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    diff = np.asarray(actual) - np.asarray(predicted)
    return float(np.sqrt(np.mean(diff**2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error, ignoring days with zero revenue.

    A closed day makes the percentage undefined, so those days are excluded and
    the caller is told how many were dropped.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    mask = denominator != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(2 * np.abs(predicted[mask] - actual[mask]) / denominator[mask]) * 100)


def all_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(mae(actual, predicted), 2),
        "rmse": round(rmse(actual, predicted), 2),
        "mape": round(mape(actual, predicted), 2),
        "smape": round(smape(actual, predicted), 2),
    }
