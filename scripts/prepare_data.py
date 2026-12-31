"""Turn the raw UCI Online Retail workbook into the daily revenue series the project uses.

Source: UCI Machine Learning Repository, "Online Retail" (ID 352), 541,909 invoice lines
from a UK online gift retailer, 2010-12-01 to 2011-12-09.

Run:  python scripts/prepare_data.py --raw data/raw/Online Retail.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "data" / "daily_revenue.csv"


def build_daily_revenue(raw_path: Path) -> pd.DataFrame:
    frame = pd.read_excel(raw_path) if raw_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(raw_path)

    frame.columns = [str(column).strip() for column in frame.columns]
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")

    # Cancellations start with C and carry a negative quantity; returns and bad prices
    # are dropped so the series measures money actually taken.
    frame = frame[~frame["InvoiceNo"].astype(str).str.startswith("C")]
    frame = frame.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    frame = frame[(frame["Quantity"] > 0) & (frame["UnitPrice"] > 0)]

    frame["Revenue"] = frame["Quantity"] * frame["UnitPrice"]
    frame["Day"] = frame["InvoiceDate"].dt.normalize()

    daily = (
        frame.groupby("Day")
        .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"), Units=("Quantity", "sum"))
        .reset_index()
        .sort_values("Day")
    )

    # A day with no invoices is a closed day, not a missing row: fill it with zero so
    # the weekly seasonality is visible to the model instead of being papered over.
    full_range = pd.date_range(daily["Day"].min(), daily["Day"].max(), freq="D")
    daily = daily.set_index("Day").reindex(full_range).rename_axis("Day").reset_index()
    for column in ("Revenue", "Orders", "Units"):
        daily[column] = daily[column].fillna(0)

    daily["Revenue"] = daily["Revenue"].round(2)
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate the raw retail workbook into a daily series.")
    parser.add_argument("--raw", type=Path, required=True, help="Path to Online Retail.xlsx (or a CSV export).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    daily = build_daily_revenue(args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output, index=False, date_format="%Y-%m-%d")

    print(f"days      : {len(daily)}")
    print(f"range     : {daily['Day'].min().date()} -> {daily['Day'].max().date()}")
    print(f"revenue   : {daily['Revenue'].sum():,.0f}")
    print(f"zero days : {(daily['Revenue'] == 0).sum()}")
    print(f"written   : {args.output}")


if __name__ == "__main__":
    main()
