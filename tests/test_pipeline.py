from __future__ import annotations

import json
from pathlib import Path

import pytest

from sales_insight.data import load_daily
from sales_insight.evaluate import evaluate
from sales_insight.report import build_report


@pytest.fixture(scope="module")
def evaluation(data_path: Path):
    return evaluate(data_path, horizon=28)


def test_backtest_uses_an_untouched_window(evaluation):
    assert evaluation.test_days == 28
    assert evaluation.train_days > 200
    assert len(evaluation.test_frame) == 28


def test_every_model_produces_finite_metrics(evaluation):
    assert len(evaluation.results) == 3
    for result in evaluation.results:
        assert all(value == value for value in result.metrics.values()), result.name  # NaN check
        assert result.metrics["mae"] > 0


def test_the_best_model_beats_the_seasonal_naive_baseline(evaluation):
    baseline = next(r for r in evaluation.results if r.name.startswith("seasonal naive"))

    assert evaluation.best.metrics["mae"] < baseline.metrics["mae"], (
        "no model beat the naive baseline - do not ship this as an improvement"
    )
    assert evaluation.best.metrics["mape"] < 35


def test_report_is_self_contained(evaluation, data_path: Path, tmp_path: Path):
    frame = load_daily(data_path)

    path = build_report(evaluation, frame, tmp_path)

    html = path.read_text(encoding="utf-8")
    assert path.name == "index.html"
    assert "Daily revenue forecast" in html
    assert "Model comparison" in html
    assert html.count("data:image/png;base64,") == 3

    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_model"] == evaluation.best.name
    assert metrics["test_days"] == 28
