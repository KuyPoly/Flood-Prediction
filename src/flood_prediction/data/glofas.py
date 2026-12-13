"""GloFAS daily river discharge and runoff aggregated to province-months.

Source: ``glofas_combined_1996-2025.nc``, the GloFAS v4 historical reanalysis
on a 0.05° grid. Each daily slot covers 24 hours: ``date`` is the start of the
period and ``valid_time`` its end. Days are assigned to months by ``date``, so
the period from 31 January to 1 February counts in January.

Variables:

- ``avg_dis``: mean river discharge over the day (m³/s). Discharge lives on the
  river network, so most cells hold small streams and a few hold the main
  river. Each day gets two province values: the **max** over the province's
  cells (the main river) and the area-weighted **mean**. Only cells with at
  least half their area inside the province count for the max, so a large
  river along the border is not credited to the neighbour. A province with no
  such cell falls back to all of its cells.
- ``rowe``: runoff water equivalent, surface plus subsurface (kg/m² per day,
  which equals mm/day). Each day gets the area-weighted mean.

Monthly columns:

- ``glofas_dis_max_mean``, ``glofas_dis_max_max``: mean and max of the daily
  river-cell max.
- ``glofas_dis_mean_mean``: mean of the daily area-weighted mean discharge.
- ``glofas_rowe_mean``, ``glofas_rowe_max``: mean and max of daily runoff
  (mm/day). The mean is per day, so months with missing days stay comparable.
- ``glofas_dis_valid_days``, ``glofas_rowe_valid_days``: days with a value.

Missing days stay missing: 2024-12-31 has no data for either variable and
``rowe`` is also missing for 1-30 January in 2024 and 2025. A month with no
valid day gets null values, not zeros.
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from flood_prediction.config import DATA
from flood_prediction.data.grid import cell_weights, weight_matrix, weighted_mean

logger = logging.getLogger(__name__)

GLOFAS = DATA / "glofas_combined_1996-2025.nc"
FIRST_MONTH = "1996-01-01"
LAST_MONTH = "2025-12-01"
RIVER_CELL_FRACTION = 0.5
CHUNK_DAYS = 1000


def _river_cells(weights: pd.DataFrame, codes: list[str], n_lon: int) -> list[np.ndarray]:
    """Return the flattened cell indices used for each province's discharge max."""
    cells = []
    for code in codes:
        own = weights[weights["province_code"] == code]
        inside = own[own["cell_fraction"] >= RIVER_CELL_FRACTION]
        chosen = inside if len(inside) else own
        cells.append((chosen["lat_index"] * n_lon + chosen["lon_index"]).to_numpy())
    return cells


def _daily_values(ds: xr.Dataset, provinces: gpd.GeoDataFrame) -> tuple[list[str], dict]:
    """Return province codes and daily (day × province) arrays for each statistic."""
    n_lat, n_lon = ds.sizes["latitude"], ds.sizes["longitude"]
    weights = cell_weights(ds["latitude"].values, ds["longitude"].values, provinces)
    codes, matrix = weight_matrix(weights, provinces, n_lat, n_lon)
    river_cells = _river_cells(weights, codes, n_lon)

    daily = {"dis_max": [], "dis_mean": [], "rowe_mean": []}
    for start in range(0, ds.sizes["valid_time"], CHUNK_DAYS):
        chunk = ds.isel(valid_time=slice(start, start + CHUNK_DAYS))
        shape = (chunk.sizes["valid_time"], n_lat * n_lon)
        dis = chunk["avg_dis"].transpose("valid_time", "latitude", "longitude").values.reshape(shape)
        rowe = chunk["rowe"].transpose("valid_time", "latitude", "longitude").values.reshape(shape)

        with np.errstate(all="ignore"):
            maxima = np.full((shape[0], len(codes)), np.nan)
            for i, cells in enumerate(river_cells):
                values = dis[:, cells]
                has_value = ~np.isnan(values).all(axis=1)
                maxima[has_value, i] = np.nanmax(values[has_value], axis=1)
        daily["dis_max"].append(maxima)
        daily["dis_mean"].append(weighted_mean(dis.astype(float), matrix))
        daily["rowe_mean"].append(weighted_mean(rowe.astype(float), matrix))
    return codes, {name: np.concatenate(parts) for name, parts in daily.items()}


def aggregate_glofas(ds: xr.Dataset, provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return monthly GloFAS features per province (see the module docstring)."""
    codes, daily = _daily_values(ds, provinces)
    months = pd.DatetimeIndex(ds["date"].values).to_period("M").to_timestamp()
    days = pd.DataFrame(
        {
            "province_code": np.tile(codes, len(months)),
            "month": np.repeat(months, len(codes)),
            **{name: values.ravel() for name, values in daily.items()},
        }
    )
    grouped = days.groupby(["province_code", "month"])
    table = pd.DataFrame(
        {
            "glofas_dis_max_mean": grouped["dis_max"].mean(),
            "glofas_dis_max_max": grouped["dis_max"].max(),
            "glofas_dis_mean_mean": grouped["dis_mean"].mean(),
            "glofas_dis_valid_days": grouped["dis_max"].count(),
            "glofas_rowe_mean": grouped["rowe_mean"].mean(),
            "glofas_rowe_max": grouped["rowe_mean"].max(),
            "glofas_rowe_valid_days": grouped["rowe_mean"].count(),
        }
    ).reset_index()
    for column in ("glofas_dis_valid_days", "glofas_rowe_valid_days"):
        table[column] = table[column].astype("int64")
    return table


def load_glofas_province_month(
    provinces: gpd.GeoDataFrame, path: str | Path = GLOFAS
) -> pd.DataFrame:
    """Read GloFAS and aggregate it to province-months for 1996-01 to 2025-12."""
    with xr.open_dataset(path) as ds:
        table = aggregate_glofas(ds[["avg_dis", "rowe"]], provinces)
    table = table[table["month"].between(FIRST_MONTH, LAST_MONTH)].reset_index(drop=True)
    short = table[(table["glofas_dis_valid_days"] < table["month"].dt.days_in_month)
                  | (table["glofas_rowe_valid_days"] < table["month"].dt.days_in_month)]
    logger.info(
        "GloFAS: %d province-months from %s to %s. Months with missing days: %s.",
        len(table),
        table["month"].min().date(),
        table["month"].max().date(),
        ", ".join(sorted(short["month"].dt.strftime("%Y-%m").unique())) or "none",
    )
    return table
