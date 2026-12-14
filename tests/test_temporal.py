import pandas as pd
import pytest

from flood_prediction.features.temporal import add_lags, add_rolling


def _grid():
    months = pd.date_range("2000-01-01", periods=5, freq="MS")
    return pd.DataFrame(
        {
            "province_code": ["KH01"] * 5 + ["KH02"] * 5,
            "month": list(months) * 2,
            "x": [1, 2, 3, 4, 5, 10, 20, 30, 40, 50],
        }
    )


def test_lag_is_previous_month_within_province():
    result = add_lags(_grid().sample(frac=1, random_state=0), ["x"], lags=(1,))

    assert result["x_lag1"].iloc[1:5].tolist() == [1, 2, 3, 4]
    assert pd.isna(result["x_lag1"].iloc[5])  # nothing carried over from KH01


def test_rolling_window_excludes_the_target_month():
    result = add_rolling(_grid(), ["x"], window=3, how="sum")

    assert result["x_roll3_sum"].iloc[3] == 1 + 2 + 3
    assert result["x_roll3_sum"].iloc[5:8].isna().all()
    assert result["x_roll3_sum"].iloc[8] == 10 + 20 + 30


def test_gap_in_months_is_rejected():
    with pytest.raises(ValueError):
        add_lags(_grid().drop(index=2), ["x"])
