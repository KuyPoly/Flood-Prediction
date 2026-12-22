"""Overlap between regular latitude/longitude grids and province polygons."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

EQUAL_AREA_CRS = "EPSG:6933"
# Cells that only touch a province can still overlap it by a floating-point
# sliver (about 1e-15 of a cell), and whether they do depends on the platform's
# GEOS/PROJ build. Overlaps below this share of a cell are treated as touching.
MIN_CELL_FRACTION = 1e-6


def cell_weights(
    latitudes: np.ndarray, longitudes: np.ndarray, provinces: gpd.GeoDataFrame
) -> pd.DataFrame:
    """Return the area (km²) of each grid cell that falls inside each province.

    Grid coordinates are cell centres. Columns: ``province_code``,
    ``lat_index``, ``lon_index``, ``area_km2`` and ``cell_fraction`` (share of
    the cell inside the province). Cells that do not overlap a province, or
    overlap it by less than ``MIN_CELL_FRACTION`` of a cell, are left out.
    """
    half_lat = abs(float(np.diff(latitudes).mean())) / 2
    half_lon = abs(float(np.diff(longitudes).mean())) / 2
    lat_index, lon_index = np.meshgrid(
        np.arange(len(latitudes)), np.arange(len(longitudes)), indexing="ij"
    )
    lat_index, lon_index = lat_index.ravel(), lon_index.ravel()
    cells = gpd.GeoDataFrame(
        {"lat_index": lat_index, "lon_index": lon_index},
        geometry=[
            box(longitudes[j] - half_lon, latitudes[i] - half_lat,
                longitudes[j] + half_lon, latitudes[i] + half_lat)
            for i, j in zip(lat_index, lon_index)
        ],
        crs="EPSG:4326",
    ).to_crs(EQUAL_AREA_CRS)
    cells["cell_km2"] = cells.area / 1e6
    pieces = gpd.overlay(
        cells,
        provinces[["province_code", "geometry"]].to_crs(EQUAL_AREA_CRS),
        how="intersection",
        keep_geom_type=True,
    )
    pieces["area_km2"] = pieces.area / 1e6
    weights = pieces.groupby(["province_code", "lat_index", "lon_index"], as_index=False).agg(
        area_km2=("area_km2", "sum"), cell_km2=("cell_km2", "first")
    )
    weights["cell_fraction"] = weights["area_km2"] / weights.pop("cell_km2")
    return weights[weights["cell_fraction"] > MIN_CELL_FRACTION].reset_index(drop=True)


def weight_matrix(
    weights: pd.DataFrame, provinces: gpd.GeoDataFrame, n_lat: int, n_lon: int
) -> tuple[list[str], np.ndarray]:
    """Return the province codes and a (province × flattened cell) area matrix.

    Raises ``ValueError`` if a province does not overlap the grid.
    """
    codes = sorted(weights["province_code"].unique())
    missing = set(provinces["province_code"]) - set(codes)
    if missing:
        raise ValueError(f"Provinces outside the grid: {sorted(missing)}")
    matrix = np.zeros((len(codes), n_lat * n_lon))
    rows = weights["province_code"].map({code: i for i, code in enumerate(codes)})
    matrix[rows, weights["lat_index"] * n_lon + weights["lon_index"]] = weights["area_km2"]
    return codes, matrix


def weighted_mean(values: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Area-weighted mean of (time × cell) ``values`` per province, skipping NaNs.

    Returns (time × province). Provinces with no valid cell get NaN.
    """
    valid = ~np.isnan(values)
    total = np.where(valid, values, 0) @ matrix.T
    area = valid.astype(matrix.dtype) @ matrix.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(area > 0, total / area, np.nan)
