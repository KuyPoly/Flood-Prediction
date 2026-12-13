import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from flood_prediction.data.glofas import aggregate_glofas

# 0.05° grid of 3 x 3 cells centred on 11.0°N, 104.0°E.
LAT = np.array([11.05, 11.0, 10.95])
LON = np.array([103.95, 104.0, 104.05])
# Period starts: all of January 1996 plus 1 February.
DATES = pd.date_range("1996-01-01", "1996-02-01", freq="D")


def _dataset(dis=1.0, rowe=2.0):
    shape = (len(DATES), len(LAT), len(LON))
    return xr.Dataset(
        {
            "avg_dis": (("valid_time", "latitude", "longitude"), np.full(shape, dis)),
            "rowe": (("valid_time", "latitude", "longitude"), np.full(shape, rowe)),
        },
        coords={
            "valid_time": DATES + pd.Timedelta(days=1),
            "date": ("valid_time", DATES),
            "latitude": LAT,
            "longitude": LON,
        },
    )


def _province(geometry=box(103.925, 10.925, 104.075, 11.075)):
    return gpd.GeoDataFrame({"province_code": ["KH01"]}, geometry=[geometry], crs="EPSG:4326")


def test_months_follow_period_start_date():
    table = aggregate_glofas(_dataset(), _province())

    # 31 January's period ends on 1 February, but it belongs to January.
    assert table["month"].tolist() == list(pd.to_datetime(["1996-01-01", "1996-02-01"]))
    assert table["glofas_dis_valid_days"].tolist() == [31, 1]


def test_missing_days_stay_missing_and_are_counted():
    ds = _dataset()
    ds["rowe"][:30] = np.nan  # like the January 2024 and 2025 runoff gap
    ds["avg_dis"][30] = np.nan  # like 31 December 2024
    january = aggregate_glofas(ds, _province()).iloc[0]

    assert january["glofas_rowe_valid_days"] == 1
    assert january["glofas_rowe_mean"] == pytest.approx(2.0)
    assert january["glofas_dis_valid_days"] == 30


def test_fully_missing_month_is_null_not_zero():
    ds = _dataset()
    ds["rowe"][:31] = np.nan
    january = aggregate_glofas(ds, _province()).iloc[0]

    assert np.isnan(january["glofas_rowe_mean"])
    assert np.isnan(january["glofas_rowe_max"])
    assert january["glofas_rowe_valid_days"] == 0


def test_discharge_max_follows_the_river_cell():
    ds = _dataset(dis=10.0)
    ds["avg_dis"][:, 1, 1] = 1000.0  # main river in the centre cell
    ds["avg_dis"][5, 1, 1] = 5000.0  # flood peak on 6 January
    january = aggregate_glofas(ds, _province()).iloc[0]

    assert january["glofas_dis_max_max"] == pytest.approx(5000.0)
    assert january["glofas_dis_max_mean"] == pytest.approx((30 * 1000 + 5000) / 31)
    assert january["glofas_dis_mean_mean"] < january["glofas_dis_max_mean"]


def test_neighbouring_river_is_ignored_by_max():
    ds = _dataset(dis=10.0)
    ds["avg_dis"][:, :, 2] = 9999.0  # big river just east of the province
    # The province covers the west and centre columns and a sliver of the east one.
    province = _province(box(103.925, 10.925, 104.03, 11.075))
    january = aggregate_glofas(ds, province).iloc[0]

    assert january["glofas_dis_max_max"] == pytest.approx(10.0)


def test_runoff_is_mean_and_max_of_daily_values():
    ds = _dataset()
    ds["rowe"][:, :, :] = np.arange(len(DATES))[:, None, None]  # 0..31 mm/day
    january = aggregate_glofas(ds, _province()).iloc[0]

    assert january["glofas_rowe_mean"] == pytest.approx(15.0)
    assert january["glofas_rowe_max"] == pytest.approx(30.0)
