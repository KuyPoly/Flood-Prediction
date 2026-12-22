import importlib.util
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_forecasts.csv"

spec = importlib.util.spec_from_file_location("gradio_app", ROOT / "app" / "gradio_app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_missing_forecast_file_gives_clear_message(tmp_path):
    forecasts, message = app.load_forecasts(tmp_path / "none.csv")
    assert forecasts is None
    assert "predict.py" in message


def test_forecast_file_missing_contract_columns_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"target_month": ["2019-09"], "province_code": ["KH01"]}).to_csv(path, index=False)
    forecasts, message = app.load_forecasts(path)
    assert forecasts is None
    assert "reported_flood_score" in message


def test_sample_forecasts_load_and_are_flagged_as_sample():
    forecasts, message = app.load_forecasts(SAMPLE)
    assert len(forecasts) == 48
    assert forecasts["target_month"].dt.day.eq(1).all()
    assert "sample" in message.lower()


def test_latest_issue_wins_when_a_month_is_forecast_twice(tmp_path):
    rows = pd.read_csv(SAMPLE).head(1)
    newer = rows.assign(forecast_issued_at="2019-09-15T00:00:00", reported_flood_score=0.9)
    path = tmp_path / "twice.csv"
    pd.concat([rows, newer]).to_csv(path, index=False)
    forecasts, _ = app.load_forecasts(path)
    assert forecasts["reported_flood_score"].tolist() == [0.9]


def test_month_view_for_available_and_missing_months():
    forecasts, _ = app.load_forecasts(SAMPLE)
    fig, summary, names = app.month_view(forecasts, 2019, 9, threshold=0.3)
    assert isinstance(fig, go.Figure)
    assert len(names) == 24
    assert "2019-09" in summary and "scored" in summary.lower()

    fig, summary, names = app.month_view(forecasts, 2019, 7, threshold=0.3)
    assert fig is None and names == []
    assert "No forecast for 2019-07" in summary and "2019-09" in summary


def test_province_view_scored_unscored_and_unavailable():
    forecasts, _ = app.load_forecasts(SAMPLE)

    text, fig = app.province_view(forecasts, 2019, 9, "Kandal", threshold=0.3)
    assert "Kandal" in text and "Observed" in text
    assert isinstance(fig, go.Figure) and len(fig.data) == 1

    text, _ = app.province_view(forecasts, 2021, 9, "Kandal", threshold=0.3)
    assert "not scored" in text.lower()

    text, fig = app.province_view(forecasts, 2021, 9, "Kep", threshold=0.3)
    assert "unavailable" in text.lower() and "GloFAS runoff missing" in text
    assert len(fig.data) == 0


def test_format_coverage_handles_json_and_text():
    assert "ERA5 valid cells (fewest in M-1 to M-3): 3" in app.format_coverage(json.dumps({"era5_valid_cells": 3}))
    assert "Status: partial" in app.format_coverage(json.dumps({"status": "partial", "glofas_runoff_days": None}))
    assert app.coverage_status(json.dumps({"status": "partial"})) == "partial"
    assert app.coverage_status("free text") is None
    assert app.format_coverage("2 of 3 inputs complete") == "2 of 3 inputs complete"
    assert "not reported" in app.format_coverage(None)


def test_evaluation_outputs_missing_and_present(tmp_path):
    table, fig, message = app.evaluation_view(tmp_path)
    assert table is None and fig is None and "evaluate.py" in message

    (tmp_path / "metrics.json").write_text(json.dumps({
        "thresholds": {"baseline": 0.2, "model": 0.25},
        "baseline": {"pr_auc": 0.15, "precision": 0.17, "recall": 0.4, "f1": 0.24, "brier": 0.055},
        "model": {"pr_auc": 0.27, "precision": 0.23, "recall": 0.7, "f1": 0.35, "brier": 0.052},
    }))
    pd.DataFrame({"y_true": [0, 1, 0, 1], "model_score": [0.1, 0.8, 0.3, 0.6],
                  "baseline_score": [0.2, 0.4, 0.3, 0.1]}).to_csv(tmp_path / "test_predictions.csv", index=False)
    table, fig, message = app.evaluation_view(tmp_path)
    assert list(table.columns) == ["Metric", "Seasonal baseline", "Logistic regression"]
    assert table.loc[table["Metric"] == "PR-AUC", "Logistic regression"].item() == "0.270"
    assert isinstance(fig, go.Figure)


def test_eda_gallery_lists_saved_charts(tmp_path):
    assert app.eda_gallery(tmp_path)[0] == []
    (tmp_path / "09_seasonal_cycles.png").write_bytes(b"png")
    items, _ = app.eda_gallery(tmp_path)
    assert items == [(str(tmp_path / "09_seasonal_cycles.png"), "Seasonal cycles")]


@pytest.mark.parametrize("path", [SAMPLE, Path("missing.csv")])
def test_app_builds_without_launching(path):
    demo = app.build_app(path)
    assert demo is not None


def test_selected_province_is_kept_across_months():
    assert app.pick_province(["Kandal", "Takeo"], "Takeo") == "Takeo"
    assert app.pick_province(["Kandal", "Takeo"], "Kep") == "Kandal"
    assert app.pick_province(["Kandal"], None) == "Kandal"
    assert app.pick_province([], "Kep") is None
