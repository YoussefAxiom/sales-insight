"""Feature engineering.

Every lag and rolling feature is shifted, so the row for day *t* only contains
information that was known before day *t*. That is the difference between a
model that looks clever in a notebook and one that would have worked on the day.
"""

from __future__ import annotations

import pandas as pd

LAGS = (7, 14, 21, 28)
ROLLING_WINDOWS = (7, 28)


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    day = result["Day"].dt
    result["day_of_week"] = day.dayofweek
    result["day_of_month"] = day.day
    result["month"] = day.month
    result["day_of_year"] = day.dayofyear
    result["is_weekend"] = (day.dayofweek >= 5).astype(int)
    result["is_sunday"] = (day.dayofweek == 6).astype(int)
    return result


def add_lag_features(frame: pd.DataFrame, lags: tuple[int, ...] = LAGS,
                     windows: tuple[int, ...] = ROLLING_WINDOWS) -> pd.DataFrame:
    result = frame.copy()
    revenue = result["Revenue"]

    for lag in lags:
        result[f"lag_{lag}"] = revenue.shift(lag)

    shifted = revenue.shift(1)
    for window in windows:
        result[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        result[f"rolling_max_{window}"] = shifted.rolling(window).max()

    result["rolling_std_7"] = shifted.rolling(7).std()
    return result


def build_supervised(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (features, target, days) with warm-up rows dropped."""
    enriched = add_lag_features(add_calendar_features(frame))
    enriched = enriched.dropna().reset_index(drop=True)

    feature_columns = [
        column for column in enriched.columns if column not in {"Day", "Revenue", "Orders", "Units"}
    ]

    return enriched[feature_columns], enriched["Revenue"], enriched["Day"]


def time_split(days: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Boolean masks for train and test, split on the calendar, never shuffled."""
    cutoff = days.max() - pd.Timedelta(days=horizon - 1)
    train_mask = days < cutoff
    test_mask = days >= cutoff
    return train_mask, test_mask
