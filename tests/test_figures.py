import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from shapely.geometry import box
from sklearn.metrics import average_precision_score

from flood_prediction.visualization.figures import (
    factor_bar,
    parse_top_factors,
    pr_curve,
    province_choropleth,
    seasonal_line,
)

PROVINCES = gpd.GeoDataFrame(
    {"province_code": ["KH01", "KH02", "KH03"], "province_name": ["One", "Two", "Three"]},
    geometry=[box(104, 11, 104.5, 11.5), box(104.5, 11, 105, 11.5), box(105, 11, 105.5, 11.5)],
    crs="EPSG:4326",
)


def test_choropleth_colours_values_and_greys_out_missing_provinces():
    df = pd.DataFrame({"province_code": ["KH01", "KH02"], "score": [0.1, np.nan]})
    fig = province_choropleth(df, "score", provinces=PROVINCES)

    assert isinstance(fig, go.Figure)
    base, values = fig.data
    assert set(base.locations) == {"KH01", "KH02", "KH03"}  # every province drawn
    assert list(values.locations) == ["KH01"]  # only provinces with a value are coloured
    assert list(values.z) == [0.1]
    assert "One" in values.text[0]


def test_choropleth_rejects_unknown_column():
    with pytest.raises(KeyError, match="missing_col"):
        province_choropleth(pd.DataFrame({"province_code": ["KH01"]}), "missing_col", provinces=PROVINCES)


@pytest.mark.parametrize(
    "value",
    [
        '[{"feature": "Rainfall M-1", "contribution": 0.8}, {"feature": "Month", "contribution": -0.3}]',
        [{"feature": "Rainfall M-1", "contribution": 0.8}, {"feature": "Month", "contribution": -0.3}],
        [["Rainfall M-1", 0.8], ["Month", -0.3]],
        '{"Rainfall M-1": 0.8, "Month": -0.3}',
        "Rainfall M-1 (+0.80); Month (-0.30)",
        "Rainfall M-1 (+0.80) | Month (−0.30)",
    ],
)
def test_parse_top_factors_accepts_common_formats(value):
    assert parse_top_factors(value) == [("Rainfall M-1", 0.8), ("Month", -0.3)]


@pytest.mark.parametrize("value", [None, np.nan, "", "[]"])
def test_parse_top_factors_empty(value):
    assert parse_top_factors(value) == []


def test_factor_bar_signs_and_order():
    row = pd.Series({"province_name": "Kandal", "top_factors": "Discharge (+1.2); Month (-0.4); Rain (+0.2)"})
    fig = factor_bar(row)
    bar = fig.data[0]

    assert list(bar.y) == ["Rain", "Month", "Discharge"]  # largest effect at the top
    assert list(bar.x) == [0.2, -0.4, 1.2]
    assert bar.marker.color[1] != bar.marker.color[2]  # lowering and raising use different colours
    assert "Kandal" in fig.layout.title.text


def test_factor_bar_title_shows_month_not_timestamp():
    row = {"province_name": "Kep", "target_month": pd.Timestamp("2019-09-01"), "top_factors": "Rain (+0.5)"}
    assert factor_bar(row).layout.title.text == "Top factors: Kep · 2019-09"


def test_factor_bar_without_factors_shows_message():
    fig = factor_bar({"top_factors": None})
    assert len(fig.data) == 0
    assert "No factors" in fig.layout.annotations[0].text


def test_seasonal_line_one_line_per_group():
    months = pd.date_range("2000-01-01", "2001-12-01", freq="MS")
    df = pd.DataFrame({
        "month": np.tile(months, 2),
        "province_code": np.repeat(["KH01", "KH02"], len(months)),
        "rain": np.concatenate([months.month * 1.0, months.month * 2.0]),
    })
    fig = seasonal_line(df, "rain", group_col="province_code")

    lines = [t for t in fig.data if t.mode and "lines" in t.mode]
    assert [t.name for t in lines] == ["KH01", "KH02"]
    assert list(lines[0].x) == list(range(1, 13))
    assert list(lines[1].y) == [2.0 * m for m in range(1, 13)]


def test_seasonal_line_band_spans_quartiles():
    df = pd.DataFrame({"month": pd.to_datetime(["2000-01-01"] * 4 + ["2000-02-01"] * 4),
                       "rain": [1, 2, 3, 4, 10, 20, 30, 40]})
    fig = seasonal_line(df, "rain")
    upper, lower = fig.data[0], fig.data[1]

    assert list(upper.y) == pytest.approx([3.25, 32.5])
    assert list(lower.y) == pytest.approx([1.75, 17.5])
    assert list(fig.data[2].y) == pytest.approx([2.5, 25])
    # The band only renders when its edges are line traces and the lower one fills up to the upper.
    assert upper.mode == "lines" and lower.mode == "lines"
    assert lower.fill == "tonexty"


def test_pr_curve_reports_average_precision():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    model = y * 0.5 + rng.random(200) * 0.6
    baseline = rng.random(200)
    fig = pr_curve(y, {"Model": model, "Baseline": baseline}, thresholds={"Model": 0.5})

    names = [t.name for t in fig.data]
    assert f"Model (PR-AUC {average_precision_score(y, model):.3f})" in names
    assert any(name.startswith("Baseline (PR-AUC") for name in names)
    assert any("No skill" in name for name in names)
    assert any("threshold" in name for name in names)
    curve = fig.data[0]
    assert not (curve.x[-1] == 0 and curve.y[-1] == 1)  # no artificial closing point
