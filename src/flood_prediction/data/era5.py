"""ERA5-Land monthly means aggregated to the modelling provinces.

Source: ``data_stream-moda.nc`` in ``era5_land_1996-2025.zip``, the ERA5-Land
"monthly averaged reanalysis" on a 0.1° grid. ``valid_time`` is the first day
of the month the values describe.

Units:

- Accumulated fields (precipitation, runoff, evaporation) are monthly means of
  daily totals in metres of water per day. They are converted to millimetres
  per month: ``value * 1000 * days_in_month``.
- Evaporation is negative in ERA5 (a flux away from the surface). Its sign is
  flipped so that positive means water lost to the air.
- Runoff (``ro``) is surface runoff (``sro``) plus sub-surface runoff
  (``ssro``), the water leaving the soil column on each grid cell. It is not
  river discharge, which comes from GloFAS.
- Temperature is converted from kelvin to °C.
- Volumetric soil water is kept in m³/m³ (fraction of the soil volume that is
  water). Layer 1 is 0-7 cm deep and layer 2 is 7-28 cm.

ERA5-Land covers land only, so sea cells are missing. Province means are
area-weighted over the valid cells that overlap each province, and
``era5_valid_cells`` counts those cells.
"""

import logging
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from flood_prediction.config import DATA, SOURCE
from flood_prediction.data.grid import cell_weights, weight_matrix, weighted_mean

logger = logging.getLogger(__name__)

ERA5_ZIP = DATA / "era5_land_1996-2025.zip"
MONTHLY_MEMBER = "data_stream-moda.nc"

# Source variable -> (output column, conversion).
VARIABLES = {
    "tp": ("era5_precip_mm", "daily_m_to_monthly_mm"),
    "ro": ("era5_runoff_mm", "daily_m_to_monthly_mm"),
    "sro": ("era5_surface_runoff_mm", "daily_m_to_monthly_mm"),
    "ssro": ("era5_subsurface_runoff_mm", "daily_m_to_monthly_mm"),
    "e": ("era5_evaporation_mm", "negative_daily_m_to_monthly_mm"),
    "t2m": ("era5_temp_c", "kelvin_to_celsius"),
    "swvl1": ("era5_soil_moisture_l1", "unchanged"),
    "swvl2": ("era5_soil_moisture_l2", "unchanged"),
}


def extract_monthly(zip_path: str | Path = ERA5_ZIP, dest: str | Path = SOURCE / "era5") -> Path:
    """Extract ``data_stream-moda.nc`` from the archive unless it is already there."""
    path = Path(dest) / MONTHLY_MEMBER
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extract(MONTHLY_MEMBER, path.parent)
        logger.info("ERA5: extracted %s to %s.", MONTHLY_MEMBER, path.parent)
    return path


def _convert(values: xr.DataArray, conversion: str) -> xr.DataArray:
    days = values["valid_time"].dt.days_in_month
    if conversion == "daily_m_to_monthly_mm":
        return values * 1000 * days
    if conversion == "negative_daily_m_to_monthly_mm":
        return -values * 1000 * days
    if conversion == "kelvin_to_celsius":
        return values - 273.15
    return values


def aggregate_era5(ds: xr.Dataset, provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return area-weighted province means for each month in ``ds``.

    One row per province and month, with ``province_code``, ``month`` (first
    day of the month), one ``era5_*`` column per entry in ``VARIABLES`` and
    ``era5_valid_cells``: the number of cells overlapping the province that have
    a precipitation value. A province with no valid cell gets null values.
    """
    weights = cell_weights(ds["latitude"].values, ds["longitude"].values, provinces)
    codes, matrix = weight_matrix(weights, provinces, ds.sizes["latitude"], ds.sizes["longitude"])

    def stack(values: xr.DataArray) -> np.ndarray:
        return values.transpose("valid_time", "latitude", "longitude").values.reshape(ds.sizes["valid_time"], -1)

    months = pd.DatetimeIndex(ds["valid_time"].values)
    columns = {}
    for source, (name, conversion) in VARIABLES.items():
        columns[name] = weighted_mean(stack(_convert(ds[source], conversion)), matrix)

    valid_tp = ~np.isnan(stack(ds["tp"]))
    columns["era5_valid_cells"] = (valid_tp.astype(int) @ (matrix > 0).T.astype(int))

    table = pd.DataFrame(
        {
            "province_code": np.tile(codes, len(months)),
            "month": np.repeat(months, len(codes)),
            **{name: values.ravel() for name, values in columns.items()},
        }
    )
    table["era5_valid_cells"] = table["era5_valid_cells"].astype("int64")
    return table.sort_values(["province_code", "month"], ignore_index=True)


def load_era5_province_month(
    provinces: gpd.GeoDataFrame, zip_path: str | Path = ERA5_ZIP
) -> pd.DataFrame:
    """Extract (if needed), read and aggregate ERA5-Land to province-months."""
    path = extract_monthly(zip_path)
    with xr.open_dataset(path) as ds:
        ds = ds[list(VARIABLES)].load()
    table = aggregate_era5(ds, provinces)
    logger.info(
        "ERA5: %d province-months from %s to %s, %d with no valid cell.",
        len(table),
        table["month"].min().date(),
        table["month"].max().date(),
        int((table["era5_valid_cells"] == 0).sum()),
    )
    return table
