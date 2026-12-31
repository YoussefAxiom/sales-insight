"""Loading and validating the daily revenue series."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("Day", "Revenue", "Orders", "Units")


class DataError(ValueError):
    """Raised when the input file cannot be used as a daily revenue series."""


def load_daily(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataError(f"{path} is missing required columns: {missing}")

    frame["Day"] = pd.to_datetime(frame["Day"], errors="coerce")
    if frame["Day"].isna().any():
        raise DataError("Day column contains values that are not dates")

    if not frame["Day"].is_monotonic_increasing:
        frame = frame.sort_values("Day").reset_index(drop=True)

    if frame["Day"].duplicated().any():
        raise DataError("Day column contains duplicate dates")

    expected = pd.date_range(frame["Day"].min(), frame["Day"].max(), freq="D")
    if len(expected) != len(frame):
        missing = expected.difference(pd.DatetimeIndex(frame["Day"]))
        preview = ", ".join(str(day.date()) for day in missing[:5])
        raise DataError(
            f"daily series has {len(missing)} missing day(s) between "
            f"{frame['Day'].min().date()} and {frame['Day'].max().date()}: {preview}"
        )

    for column in ("Revenue", "Orders", "Units"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise DataError(f"{column} contains missing or non-numeric values")
        if (frame[column] < 0).any():
            raise DataError(f"{column} contains negative values")

    if len(frame) < 60:
        raise DataError(f"need at least 60 days to model seasonality, got {len(frame)}")

    return frame.reset_index(drop=True)
