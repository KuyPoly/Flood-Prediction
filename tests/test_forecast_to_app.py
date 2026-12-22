"""The forecasts written by inference must load and display in the Gradio app."""

import importlib.util
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from test_inference import FakeModel, _data

from flood_prediction.models.inference import predict

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gradio_app", ROOT / "app" / "gradio_app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_inference_output_renders_in_the_app(tmp_path):
    data = _data(3, glofas_rowe_valid_days_lag3=[30.0, 1.0, 30.0], glofas_dis_valid_days_lag1=[31.0, 31.0, 28.0])
    path = tmp_path / "forecasts.csv"
    predict("2019-09", data, FakeModel()).to_csv(path, index=False)

    forecasts, _ = app.load_forecasts(path)
    fig, summary, names = app.month_view(forecasts, 2019, 9, threshold=0.3)
    assert isinstance(fig, go.Figure) and names == ["A", "B", "C"]
    assert "Score unavailable (grey on the map): B" in summary
    assert "some input days missing: C" in summary

    text, fig = app.province_view(forecasts, 2019, 9, "A", threshold=0.3)
    assert "Score: 0.40" in text and "flood reported in CamDi" in text
    assert [round(v, 2) for v in fig.data[0].x] == [0.1, 0.5, -0.9]
    assert "time of year" in fig.data[0].y

    text, fig = app.province_view(forecasts, 2019, 9, "B", threshold=0.3)
    assert "Score unavailable" in text and "coverage too low" in text
    assert len(fig.data) == 0


def test_legacy_text_factors_still_render():
    row = pd.Series({"province_name": "A", "target_month": "2019-09",
                     "top_factors": "time of year -0.90; discharge max (t-1) +0.50"})
    fig = app.factor_bar(row)
    assert list(fig.data[0].y) == ["discharge max (t-1)", "time of year"]
