import numpy as np
import pandas as pd

from flood_prediction.models.inference import COLUMNS, feature_label, predict


class FakeModel:
    def predict_proba(self, df):
        return pd.Series(0.4, index=df.index)

    def contributions(self, df):
        return pd.DataFrame(
            {"era5_precip_mm_roll3_sum": 0.1, "month_cos": -0.9, "glofas_dis_max_max_lag1": 0.5,
             "area_km2": 0.01},
            index=df.index,
        )


def _data():
    return pd.DataFrame(
        {
            "province_code": ["KH01", "KH02"],
            "province_name": ["A", "B"],
            "month": pd.Timestamp("2019-09-01"),
            "reported_flood": pd.array([1, pd.NA], dtype="Int8"),
            "has_full_history": [True, False],
            "era5_valid_cells_lag1": [5.0, 5.0],
            "glofas_dis_valid_days_lag1": [31.0, 31.0],
            "glofas_rowe_valid_days_lag1": [31.0, 31.0],
        }
    )


def test_forecast_follows_the_contract():
    result = predict("2019-09", _data(), FakeModel())

    assert list(result.columns) == COLUMNS
    assert result["forecast_issued_at"].iloc[0] == "2019-08-31"
    assert result["reported_flood_score"].iloc[0] == 0.4
    assert result["top_factors"].iloc[0] == (
        "time of year -0.90; discharge max (t-1) +0.50; rainfall 3-mo sum +0.10"
    )
    assert np.isnan(result["reported_flood_score"].iloc[1])
    assert result["input_coverage"].iloc[1].startswith("unavailable")


def test_missing_month_is_unavailable_not_an_error():
    result = predict("2030-01", _data(), FakeModel())

    assert len(result) == 2
    assert result["reported_flood_score"].isna().all()
    assert result["input_coverage"].str.startswith("unavailable").all()


def test_feature_labels():
    assert feature_label("era5_temp_c_lag2") == "temperature (t-2)"
    assert feature_label("glofas_rowe_mean_roll3_mean") == "GloFAS runoff 3-mo mean"
    assert feature_label("elev_std") == "elevation spread"
