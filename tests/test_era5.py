import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from flood_prediction.data.era5 import (
    VARIABLES,
    aggregate_era5,
    cell_weights,
    extract_monthly,
)

LAT = np.array([11.2, 11.1, 11.0])  # north to south, as in ERA5
LON = np.array([104.0, 104.1, 104.2])
MONTHS = pd.to_datetime(["1996-02-01", "1996-09-01"])


def _dataset(fill=None):
    """Synthetic ERA5-Land monthly means, with every variable set to ``fill``."""
    shape = (len(MONTHS), len(LAT), len(LON))
    fill = fill or {}
    data = {name: (("valid_time", "latitude", "longitude"), np.full(shape, fill.get(name, 0.0)))
            for name in VARIABLES}
    return xr.Dataset(data, coords={"valid_time": MONTHS, "latitude": LAT, "longitude": LON})


def _provinces(*geometries):
    codes = [f"KH{i + 1:02d}" for i in range(len(geometries))]
    return gpd.GeoDataFrame({"province_code": codes}, geometry=list(geometries), crs="EPSG:4326")


def test_cell_weights_use_overlap_area():
    # Covers the whole centre cell and half of the cell to its east.
    province = _provinces(box(104.05, 11.05, 104.2, 11.15))
    weights = cell_weights(LAT, LON, province).set_index(["lat_index", "lon_index"])["area_km2"]

    assert set(weights.index) == {(1, 1), (1, 2)}
    assert weights[(1, 2)] / weights[(1, 1)] == pytest.approx(0.5, rel=1e-3)
    assert weights[(1, 1)] == pytest.approx(11.1 * 10.9 * 1.0, rel=0.05)  # ~0.1° cell at 11°N


def test_cells_that_only_touch_by_a_rounding_sliver_are_left_out():
    # The northern edge reaches 1e-12 deg into the top row of cells: the kind of
    # sliver that rounding produces on some platforms where the edges should meet.
    province = _provinces(box(104.05, 11.05, 104.2, 11.15 + 1e-12))
    weights = cell_weights(LAT, LON, province)

    assert set(zip(weights["lat_index"], weights["lon_index"])) == {(1, 1), (1, 2)}


def test_units_are_converted_per_month():
    ds = _dataset({"tp": 0.01, "ro": 0.002, "e": -0.003, "t2m": 300.0, "swvl1": 0.4})
    table = aggregate_era5(ds, _provinces(box(104.05, 11.05, 104.15, 11.15)))
    feb, sep = table.iloc[0], table.iloc[1]

    assert feb["era5_precip_mm"] == pytest.approx(290)  # 10 mm/day x 29 days (1996 leap year)
    assert sep["era5_precip_mm"] == pytest.approx(300)
    assert sep["era5_runoff_mm"] == pytest.approx(60)
    assert sep["era5_evaporation_mm"] == pytest.approx(90)  # sign flipped to positive
    assert sep["era5_temp_c"] == pytest.approx(26.85)
    assert sep["era5_soil_moisture_l1"] == pytest.approx(0.4)


def test_mean_is_area_weighted_and_skips_missing_cells():
    ds = _dataset()
    ds["t2m"][:] = 273.15
    ds["t2m"][:, 1, 1] = 273.15 + 30  # full cell
    ds["t2m"][:, 1, 2] = 273.15 + 60  # half cell
    for name in ds.data_vars:
        ds[name][:, 1, 0] = np.nan  # sea cell inside the province
    province = _provinces(box(103.95, 11.05, 104.2, 11.15))
    table = aggregate_era5(ds, province)

    assert table["era5_temp_c"].iloc[0] == pytest.approx((30 * 1 + 60 * 0.5) / 1.5, rel=1e-3)
    assert table["era5_valid_cells"].tolist() == [2, 2]


def test_province_with_only_missing_cells_is_null():
    ds = _dataset({"tp": 0.01})
    ds["tp"][:, 0, 0] = np.nan
    for name in ds.data_vars:
        ds[name][:, 0, 0] = np.nan
    provinces = _provinces(box(104.05, 11.05, 104.15, 11.15), box(103.96, 11.16, 104.04, 11.24))
    table = aggregate_era5(ds, provinces).set_index(["province_code", "month"])

    sea = table.xs("KH02")
    assert sea["era5_precip_mm"].isna().all()
    assert (sea["era5_valid_cells"] == 0).all()
    assert table.xs("KH01")["era5_precip_mm"].notna().all()


def test_output_follows_contract():
    table = aggregate_era5(_dataset(), _provinces(box(104.05, 11.05, 104.15, 11.15)))

    assert list(table.columns[:2]) == ["province_code", "month"]
    assert table["month"].tolist() == list(MONTHS)
    assert all(c.startswith("era5_") for c in table.columns[2:])
    assert table["era5_valid_cells"].dtype == "int64"


def test_extract_monthly_only_extracts_once(tmp_path):
    archive = tmp_path / "era5.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("data_stream-moda.nc", b"fake")
        zf.writestr("other.nc", b"skip")

    path = extract_monthly(archive, tmp_path / "source")
    assert path.read_bytes() == b"fake"
    assert not (tmp_path / "source" / "other.nc").exists()

    path.write_bytes(b"cached")
    assert extract_monthly(archive, tmp_path / "source").read_bytes() == b"cached"
