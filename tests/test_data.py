from __future__ import annotations

import pandas as pd
import pytest

from sales_insight.data import DataError, load_daily


def write(tmp_path, rows, header="Day,Revenue,Orders,Units"):
    path = tmp_path / "series.csv"
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_loads_a_sorted_series(data_path):
    frame = load_daily(data_path)

    assert len(frame) > 300
    assert frame["Day"].is_monotonic_increasing
    assert (frame["Revenue"] >= 0).all()
    assert frame["Day"].dt.date.nunique() == len(frame)


def test_unsorted_input_is_sorted(tmp_path):
    days = pd.date_range("2024-01-01", periods=90, freq="D")
    rows = [f"{day.date()},{index * 10},1,1" for index, day in enumerate(days)][::-1]
    frame = load_daily(write(tmp_path, rows))

    assert frame["Day"].is_monotonic_increasing


def test_missing_column_is_rejected(tmp_path):
    path = write(tmp_path, ["2024-01-01,10,1,1"], header="Day,Revenue,Orders")

    with pytest.raises(DataError, match="missing required columns"):
        load_daily(path)


def test_duplicate_days_are_rejected(tmp_path):
    rows = [f"2024-01-01,{value},1,1" for value in range(1, 61)] + ["2024-01-01,5,1,1"]

    with pytest.raises(DataError, match="duplicate"):
        load_daily(write(tmp_path, rows))


def test_negative_revenue_is_rejected(tmp_path):
    days = pd.date_range("2024-01-01", periods=70, freq="D")
    rows = [f"{day.date()},{-5 if index == 9 else 10},1,1" for index, day in enumerate(days)]

    with pytest.raises(DataError, match="negative"):
        load_daily(write(tmp_path, rows))


def test_short_series_is_rejected(tmp_path):
    days = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = [f"{day.date()},10,1,1" for day in days]

    with pytest.raises(DataError, match="at least 60 days"):
        load_daily(write(tmp_path, rows))


def test_a_gap_in_the_calendar_is_rejected(tmp_path):
    days = pd.date_range("2024-01-01", periods=70, freq="D")
    rows = [f"{day.date()},10,1,1" for day in days if day != pd.Timestamp("2024-02-10")]

    with pytest.raises(DataError, match="missing day"):
        load_daily(write(tmp_path, rows))
