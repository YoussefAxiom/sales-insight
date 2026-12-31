from __future__ import annotations

import pandas as pd

from sales_insight.features import add_calendar_features, add_lag_features, build_supervised


def frame(days: int = 90) -> pd.DataFrame:
    day = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame({"Day": day, "Revenue": [100.0 + i for i in range(days)], "Orders": 1, "Units": 1})


def test_lag_features_look_only_backwards():
    enriched = add_lag_features(frame())

    for index in (40, 55):
        assert enriched.loc[index, "lag_7"] == enriched.loc[index - 7, "Revenue"]
        assert enriched.loc[index, "lag_28"] == enriched.loc[index - 28, "Revenue"]


def test_rolling_mean_excludes_the_current_day():
    enriched = add_lag_features(frame())

    expected = enriched.loc[34:40, "Revenue"].mean()  # the seven days before day 41
    assert enriched.loc[41, "rolling_mean_7"] == expected


def test_calendar_features_match_the_date():
    enriched = add_calendar_features(frame())

    monday = enriched[enriched["Day"] == pd.Timestamp("2024-01-01")].iloc[0]
    assert monday["day_of_week"] == 0
    assert monday["is_weekend"] == 0

    sunday = enriched[enriched["Day"] == pd.Timestamp("2024-01-07")].iloc[0]
    assert sunday["is_sunday"] == 1


def test_supervised_frame_has_no_missing_values_and_no_target_leak():
    features, target, days = build_supervised(frame())

    assert not features.isna().any().any()
    assert "Revenue" not in features.columns
    assert len(features) == len(target) == len(days)
    assert features.shape[1] >= 10
