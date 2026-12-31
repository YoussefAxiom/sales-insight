"""Command line entry point: `python -m sales_insight.cli <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_daily
from .evaluate import evaluate
from .report import build_report

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA = ROOT / "data" / "daily_revenue.csv"
DEFAULT_REPORT_DIR = ROOT / "reports"


def command_evaluate(args) -> None:
    evaluation = evaluate(args.data, horizon=args.horizon)
    print(json.dumps(evaluation.to_dict(), indent=2))


def command_report(args) -> None:
    frame = load_daily(args.data)
    evaluation = evaluate(args.data, horizon=args.horizon)
    path = build_report(evaluation, frame, args.output)
    print(f"best model : {evaluation.best.name}")
    print(f"mae        : {evaluation.best.metrics['mae']:,.2f}")
    print(f"report     : {path}")
    print(f"metrics    : {path.parent / 'metrics.json'}")


def command_forecast(args) -> None:
    evaluation = evaluate(args.data, horizon=args.horizon)
    best = evaluation.best
    predicted = evaluation.predictions[best.name]
    for day, value in zip(evaluation.test_frame["Day"], predicted):
        print(f"{day.date()}  {value:12,.0f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sales-insight", description="Daily retail revenue forecasts.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--horizon", type=int, default=28, help="evaluation window in days")
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = sub.add_parser("evaluate", help="print the metrics table as JSON")
    evaluate_parser.set_defaults(func=command_evaluate)

    report_parser = sub.add_parser("report", help="write the HTML report and metrics.json")
    report_parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_DIR)
    report_parser.set_defaults(func=command_report)

    forecast_parser = sub.add_parser("forecast", help="print the best model's forecast for the window")
    forecast_parser.set_defaults(func=command_forecast)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
