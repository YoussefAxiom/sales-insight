from __future__ import annotations

import pandas as pd

from sales_insight.models import SeasonalNaive


def history(days: int = 60) -> pd.Series:
    day = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.Series([100.0 + index for index in range(days)], index=day)


def test_seasonal_naive_predicts_the_same_weekday_last_week():
    past = history()
    model = SeasonalNaive().fit(past)
    target_days = pd.Series(pd.to_datetime(["2024-02-20", "2024-02-25"]))

    predicted = model.predict(target_days)

    for day, value in zip(target_days, predicted):
        assert value == past[day - pd.Timedelta(days=7)]


def test_seasonal_naive_falls_back_to_the_mean_when_the_day_is_unknown():
    past = history()
    model = SeasonalNaive().fit(past)

    predicted = model.predict(pd.Series(pd.to_datetime(["2024-09-01"])))

    assert predicted[0] == past.mean()
