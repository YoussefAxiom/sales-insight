"""Charts and a self-contained HTML report.

The report has no external assets: images are embedded as base64, so the file can
be opened offline or dropped on GitHub Pages and still render.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluate import Evaluation  # noqa: E402

ACCENT = "#1a56db"
MUTED = "#667085"
WARN = "#b54708"


def _to_base64(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def forecast_chart(evaluation: Evaluation, best: str) -> str:
    figure, axis = plt.subplots(figsize=(10, 4.2))
    days = evaluation.test_frame["Day"]
    axis.plot(days, evaluation.actual, label="actual", color="#101828", linewidth=2)
    axis.plot(days, evaluation.predictions[best], label=best, color=ACCENT, linewidth=2)
    baseline = "seasonal naive (t-7)"
    if baseline in evaluation.predictions:
        axis.plot(days, evaluation.predictions[baseline], label=baseline, color=MUTED,
                  linewidth=1.5, linestyle="--")
    axis.set_title("Last 28 days: actual vs forecast", loc="left", fontsize=12)
    axis.set_ylabel("Revenue")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.autofmt_xdate(rotation=30)
    return _to_base64(figure)


def weekday_chart(frame: pd.DataFrame) -> str:
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    averages = frame.groupby(frame["Day"].dt.dayofweek)["Revenue"].mean().reindex(range(7), fill_value=0)

    figure, axis = plt.subplots(figsize=(10, 3.4))
    axis.bar(weekdays, averages.to_numpy(), color=ACCENT)
    axis.set_title("Average revenue by weekday (whole history)", loc="left", fontsize=12)
    axis.set_ylabel("Revenue")
    axis.grid(axis="y", alpha=0.25)
    return _to_base64(figure)


def history_chart(frame: pd.DataFrame, horizon: int) -> str:
    figure, axis = plt.subplots(figsize=(10, 3.4))
    cutoff = frame["Day"].max() - pd.Timedelta(days=horizon - 1)
    axis.plot(frame["Day"], frame["Revenue"], color=ACCENT, linewidth=1)
    axis.axvspan(cutoff, frame["Day"].max(), color=WARN, alpha=0.12)
    axis.set_title("Daily revenue, full history (shaded = evaluation window)", loc="left", fontsize=12)
    axis.set_ylabel("Revenue")
    axis.grid(alpha=0.25)
    return _to_base64(figure)


def build_report(evaluation: Evaluation, frame: pd.DataFrame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    best = evaluation.best

    metrics_rows = "\n".join(
        f"<tr><td>{result.name}</td><td class='num'>{result.metrics['mae']:,.0f}</td>"
        f"<td class='num'>{result.metrics['rmse']:,.0f}</td><td class='num'>{result.metrics['mape']:.1f}%</td>"
        f"<td class='num'>{result.metrics['smape']:.1f}%</td></tr>"
        for result in evaluation.results
    )

    baseline = next((r for r in evaluation.results if r.name.startswith("seasonal naive")), None)
    improvement = ""
    if baseline and baseline.name != best.name:
        delta = (baseline.metrics["mae"] - best.metrics["mae"]) / baseline.metrics["mae"] * 100
        improvement = f"{delta:.0f}% lower MAE than the seasonal-naive baseline"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>sales-insight · daily revenue forecast</title>
<style>
  body {{ margin: 0; background: #f5f6f8; color: #101828; font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }}
  main {{ max-width: 980px; margin: 0 auto; padding: 40px 20px 80px; }}
  h1 {{ font-size: 30px; margin: 0 0 6px; letter-spacing: -0.5px; }}
  h2 {{ font-size: 17px; margin: 34px 0 12px; }}
  p.sub {{ color: #667085; margin: 0 0 26px; }}
  .card {{ background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
  img {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #e4e7ec; }}
  th {{ color: #667085; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.best td {{ background: #eef4ff; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ color: #667085; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .note {{ color: #667085; font-size: 13px; }}
  footer {{ color: #667085; font-size: 12px; text-align: center; margin-top: 40px; }}
</style>
</head>
<body>
<main>
  <h1>Daily revenue forecast</h1>
  <p class="sub">UCI Online Retail (541,909 invoice lines, 2010-12-01 to 2011-12-09), aggregated to daily revenue.
     Every model is scored on the same untouched last 28 days, one day at a time.</p>

  <div class="kpis">
    <div class="kpi"><div class="label">Best model</div><div class="value">{best.name}</div></div>
    <div class="kpi"><div class="label">MAE</div><div class="value">{best.metrics['mae']:,.0f}</div></div>
    <div class="kpi"><div class="label">MAPE</div><div class="value">{best.metrics['mape']:.1f}%</div></div>
    <div class="kpi"><div class="label">Evaluation window</div><div class="value">{evaluation.test_days} days</div></div>
  </div>

  <div class="card"><img alt="Actual vs forecast" src="data:image/png;base64,{forecast_chart(evaluation, best.name)}" /></div>

  <h2>Model comparison (last {evaluation.test_days} days)</h2>
  <div class="card">
    <table>
      <thead><tr><th>Model</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">MAPE</th><th class="num">sMAPE</th></tr></thead>
      <tbody>
      {metrics_rows}
      </tbody>
    </table>
    <p class="note">{improvement + '. ' if improvement else ''}Trained on {evaluation.train_days} days, scored on {evaluation.test_days}. MAPE ignores closed days with zero revenue.</p>
  </div>

  <div class="card"><img alt="Revenue by weekday" src="data:image/png;base64,{weekday_chart(frame)}" /></div>
  <div class="card"><img alt="Full history" src="data:image/png;base64,{history_chart(frame, evaluation.horizon_days)}" /></div>

  <footer>Generated by sales-insight · reproducible with <code>python -m sales_insight.cli report</code></footer>
</main>
</body>
</html>
"""

    report_path = output_dir / "index.html"
    report_path.write_text(html, encoding="utf-8")

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(evaluation.to_dict(), indent=2) + "\n", encoding="utf-8")

    return report_path
