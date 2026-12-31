# sales-insight

Daily revenue forecasting on a real retail dataset: what a shop takes tomorrow, modelled honestly,
with the baseline it has to beat printed next to it.

**Live report:** https://youssefaxiom.github.io/sales-insight/

![Report](docs/screenshots/report.png)

## The question

A shop owner plans staff, stock and cash by day. "Roughly like last week" is the usual method. This
project asks a narrower, checkable question: **can a model beat "same weekday last week" on the days
it has never seen, and by how much?**

## Data

[UCI Machine Learning Repository, *Online Retail*](https://archive.ics.uci.edu/dataset/352/online+retail)
- 541,909 invoice lines from a UK online gift retailer, 2010-12-01 to 2011-12-09.

`scripts/prepare_data.py` cleans it (drops cancellations, returns, zero and negative prices), computes
`Quantity x UnitPrice` and aggregates to **374 days** of revenue, orders and units. Days with no
invoices are kept as zero rather than dropped: a closed Sunday is information, not a gap.

The aggregated series (`data/daily_revenue.csv`, 374 rows) is committed so the project runs and tests
without downloading anything. The raw workbook is not committed; `make data` regenerates the CSV.

## Method

- **Split**: the last 28 days are never used for fitting. Everything before that trains the models.
- **Horizon**: one day ahead. On the morning of day *t* the shop knows every actual up to *t-1*, so the
  features for *t* are lags (7, 14, 21, 28 days), rolling means/maxima (7, 28 days), a rolling standard
  deviation and calendar fields. Nothing reads the day it predicts.
- **Models**: seasonal naive (the baseline), ridge regression, gradient boosting.
- **Metrics**: MAE, RMSE, MAPE and sMAPE. MAPE ignores closed days, where a percentage is undefined,
  and the report says so.

## Results (last 28 days, 2011-11-12 to 2011-12-09)

| model | MAE | RMSE | MAPE | sMAPE |
| --- | --- | --- | --- | --- |
| **gradient boosting** | **14,203** | **29,819** | **21.2%** | 29.8% |
| seasonal naive (t-7) | 15,960 | 32,310 | 25.3% | 24.6% |
| ridge regression | 16,853 | 31,350 | 21.8% | 49.8% |

Gradient boosting is **11% better than the baseline on MAE**. That is a real but modest win, and the
report keeps the baseline visible instead of hiding it.

What the numbers do not say: the last day of the series (2011-12-09) is an outlier at roughly 200k
against a ~56k daily average, and every model misses it. One day drags the MAE up; a shop would care
about that day more than about the average.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
sales-insight report     # writes reports/index.html and reports/metrics.json
sales-insight evaluate   # prints the metrics table as JSON
pytest                   # 18 tests
```

`make data` re-downloads the raw workbook and rebuilds `data/daily_revenue.csv`.

## Project layout

```
src/sales_insight/
├── data.py        loading and validation (fails loudly on gaps, duplicates, negatives)
├── features.py    calendar, lag and rolling features - all shifted, no leakage
├── models.py      seasonal naive, ridge, gradient boosting
├── metrics.py     MAE, RMSE, MAPE, sMAPE
├── evaluate.py    the time-based backtest
├── report.py      charts and a self-contained HTML report
└── cli.py         `sales-insight report | evaluate | forecast`
scripts/prepare_data.py   raw workbook -> daily series
tests/                    18 tests, including a release gate on model quality
```

## What I tried and rejected

Holiday flags (UK bank holidays) and a "days to Christmas" feature **made the backtest worse** - MAE
went from 14,203 to 14,660 - so they are not in the model. The numbers are in this repository's
history rather than in a slide.

## Honest limitations

- One year of one retailer's data. A different shop, country or product mix would need its own history.
- One-day-ahead only. A 28-day forecast needs recursive prediction and will be much less accurate.
- No promotion, price or weather data, which is most of what actually moves retail revenue.
- The dataset has no stock-outs, so "revenue" is demand only when the shelf was full.
- The evaluation window is December, the busiest month: expect the error to look better in a quiet month.

## Deployment

Every push to `main` runs the pipeline and publishes `reports/` to GitHub Pages
(`.github/workflows/pages.yml`), so the live page is always generated from the committed data and code
- not a hand-made dashboard that can drift from the numbers.

## Related

Built while working through the Kaggle Python / Pandas / Intro to Machine Learning track. No certificate
is claimed here; the code and the numbers are the evidence.
