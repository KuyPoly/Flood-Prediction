import json

import numpy as np
import pandas as pd

from flood_prediction.models.inference import COLUMNS, feature_label, predict


class FakeModel:
    features = ("era5_precip_mm_lag1",)

    def predict_proba(self, df):
        return pd.Series(0.4, index=df.index)

    def contributions(self, df):
        return pd.DataFrame(
            {"era5_precip_mm_roll3_sum": 0.1, "month_cos": -0.9, "glofas_dis_max_max_lag1": 0.5,
             "area_km2": 0.01},
            index=df.index,
        )


def _data(n=2, **overrides):
    """Rows for 2019-09; the lag months 2019-08, -07 and -06 have 31, 31 and 30 days."""
    data = {
        "province_code": [f"KH{i + 1:02d}" for i in range(n)],
        "province_name": [chr(ord("A") + i) for i in range(n)],
        "month": pd.Timestamp("2019-09-01"),
        "reported_flood": pd.array([1] + [pd.NA] * (n - 1), dtype="Int8"),
        "has_full_history": [True] * n,
        "era5_precip_mm_lag1": [100.0] * n,
    }
    for k, days in ((1, 31), (2, 31), (3, 30)):
        data[f"era5_valid_cells_lag{k}"] = [5.0] * n
        data[f"glofas_dis_valid_days_lag{k}"] = [float(days)] * n
        data[f"glofas_rowe_valid_days_lag{k}"] = [float(days)] * n
    data.update(overrides)
    return pd.DataFrame(data)


def _coverage(result, i):
    return json.loads(result["input_coverage"].iloc[i])


def test_forecast_follows_the_contract():
    result = predict("2019-09", _data(has_full_history=[True, False]), FakeModel())

    assert list(result.columns) == COLUMNS
    assert result["forecast_issued_at"].iloc[0] == "2019-08-31"
    assert result["reported_flood_score"].iloc[0] == 0.4
    assert json.loads(result["top_factors"].iloc[0]) == [
        {"feature": "time of year", "contribution": -0.9},
        {"feature": "discharge max (t-1)", "contribution": 0.5},
        {"feature": "rainfall 3-mo sum", "contribution": 0.1},
    ]
    assert _coverage(result, 0) == {
        "status": "complete", "era5_valid_cells": 5,
        "glofas_discharge_days": "100%", "glofas_runoff_days": "100%",
    }
    assert np.isnan(result["reported_flood_score"].iloc[1])
    assert _coverage(result, 1)["status"] == "unavailable"
    assert "lag history" in _coverage(result, 1)["reason"]


def test_missing_month_is_unavailable_not_an_error():
    result = predict("2030-01", _data(), FakeModel())

    assert len(result) == 2
    assert result["reported_flood_score"].isna().all()
    assert all(_coverage(result, i)["status"] == "unavailable" for i in range(2))


def test_partial_coverage_is_scored_and_flagged():
    # One missing day of runoff in 2019-07 (lag 2).
    result = predict("2019-09", _data(glofas_rowe_valid_days_lag2=[30.0, 31.0]), FakeModel())

    assert result["reported_flood_score"].notna().all()
    assert _coverage(result, 0)["status"] == "partial"
    assert _coverage(result, 0)["glofas_runoff_days"] == "97%"
    assert _coverage(result, 1)["status"] == "complete"


def test_low_coverage_in_any_lag_month_is_not_scored():
    # One day of runoff in 2019-06 (lag 3), as in GloFAS 2024-01 and 2025-01.
    result = predict("2019-09", _data(glofas_rowe_valid_days_lag3=[1.0, 30.0]), FakeModel())

    assert np.isnan(result["reported_flood_score"].iloc[0])
    assert result["top_factors"].iloc[0] == ""
    assert _coverage(result, 0)["status"] == "unavailable"
    assert "coverage too low" in _coverage(result, 0)["reason"]
    assert result["reported_flood_score"].iloc[1] == 0.4


def test_missing_feature_is_not_imputed():
    result = predict("2019-09", _data(era5_precip_mm_lag1=[np.nan, 100.0]), FakeModel())

    assert np.isnan(result["reported_flood_score"].iloc[0])
    assert "input is missing" in _coverage(result, 0)["reason"]
    assert result["reported_flood_score"].iloc[1] == 0.4


def test_feature_labels():
    assert feature_label("era5_temp_c_lag2") == "temperature (t-2)"
    assert feature_label("glofas_rowe_mean_roll3_mean") == "GloFAS runoff 3-mo mean"
    assert feature_label("elev_std") == "elevation spread"
