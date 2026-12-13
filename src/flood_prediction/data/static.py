"""Static terrain and basin features per modelling province.

Sources:

- HydroSHEDS 15 arc-second (about 460 m) rasters, read straight from their ZIP
  archives with a window around Cambodia so the full Asia tiles are never
  loaded: ``hyd_as_dem_15s`` (elevation, m) and ``hyd_as_acc_15s`` (flow
  accumulation, the number of upstream cells draining through each cell).
- ``hydrobasin_l3_mekong.csv``: basin polygons stored as WKT. Despite its name,
  it holds HydroBASINS major basins (``MAJ_NAME``). Only the Mekong, the Gulf of
  Thailand Coast and the Viet Nam Coast overlap Cambodia. Rows without a name
  repeat other polygons and are dropped.

Columns (one row per province):

- ``area_km2``: province area in an equal-area projection.
- ``elev_mean``, ``elev_std``: elevation statistics (m).
- ``elev_low_share``: share of the province below ``LOW_LYING_M`` metres.
- ``flowacc_log_max``: log(1 + flow accumulation) of the province's largest
  river cell. ``flowacc_log_mean``: its mean over all cells.
- ``basin_main``: the basin covering most of the province, with
  ``basin_main_share``; ``basin_mekong_share``: share inside the Mekong basin.

Raster statistics use the cells whose centre is inside the province, weighted
by cos(latitude) so they are area-weighted. Nodata cells (the sea) are skipped.
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.windows import from_bounds

from flood_prediction.config import DATA
from flood_prediction.data.grid import EQUAL_AREA_CRS

logger = logging.getLogger(__name__)

DEM = f"zip://{DATA / 'hyd_as_dem_15s.zip'}!hyd_as_dem_15s.tif"
FLOW_ACC = f"zip://{DATA / 'hyd_as_acc_15s.zip'}!hyd_as_acc_15s.tif"
BASINS = DATA / "hydrobasin_l3_mekong.csv"
LOW_LYING_M = 10
MARGIN_DEG = 0.05


def _read_clipped(path, provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return one row per valid raster cell inside a province.

    Columns: ``province_code``, ``value`` and ``weight`` (cos latitude).
    """
    with rasterio.open(path) as src:
        left, bottom, right, top = provinces.to_crs(src.crs).total_bounds
        window = from_bounds(
            left - MARGIN_DEG, bottom - MARGIN_DEG, right + MARGIN_DEG, top + MARGIN_DEG,
            src.transform,
        ).round_offsets().round_lengths()
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        values = src.read(1, window=window, masked=True)
        transform = src.window_transform(window)

    labels = features.rasterize(
        ((geom, i + 1) for i, geom in enumerate(provinces.geometry)),
        out_shape=values.shape,
        transform=transform,
        fill=0,
        dtype="int32",
    )
    rows = np.arange(values.shape[0])
    latitudes = transform.f + (rows + 0.5) * transform.e
    weight = np.broadcast_to(np.cos(np.radians(latitudes))[:, None], values.shape)

    keep = (labels > 0) & ~np.ma.getmaskarray(values)
    codes = provinces["province_code"].to_numpy()
    return pd.DataFrame(
        {
            "province_code": codes[labels[keep] - 1],
            "value": values.data[keep].astype(float),
            "weight": weight[keep],
        }
    )


def _weighted_stats(cells: pd.DataFrame) -> pd.DataFrame:
    weighted = cells.assign(wx=cells["value"] * cells["weight"])
    grouped = weighted.groupby("province_code")
    mean = grouped["wx"].sum() / grouped["weight"].sum()
    deviation = (cells["value"] - cells["province_code"].map(mean)) ** 2 * cells["weight"]
    std = np.sqrt(deviation.groupby(cells["province_code"]).sum() / grouped["weight"].sum())
    return pd.DataFrame({"mean": mean, "std": std, "max": grouped["value"].max()})


def terrain_features(dem_path, acc_path, provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return elevation and flow-accumulation statistics per province."""
    dem = _read_clipped(dem_path, provinces)
    elevation = _weighted_stats(dem)
    low = dem.assign(w_low=dem["weight"] * (dem["value"] < LOW_LYING_M))
    low_share = low.groupby("province_code")["w_low"].sum() / low.groupby("province_code")["weight"].sum()

    acc = _read_clipped(acc_path, provinces)
    flow = _weighted_stats(acc.assign(value=np.log1p(acc["value"])))

    table = pd.DataFrame(
        {
            "elev_mean": elevation["mean"],
            "elev_std": elevation["std"],
            "elev_low_share": low_share,
            "flowacc_log_max": flow["max"],
            "flowacc_log_mean": flow["mean"],
        }
    )
    missing = set(provinces["province_code"]) - set(table.index)
    if missing:
        raise ValueError(f"No raster cells inside provinces: {sorted(missing)}")
    return table.rename_axis("province_code").reset_index()


def load_basins(path: str | Path = BASINS) -> gpd.GeoDataFrame:
    """Return named major basins as valid polygons, one row per basin."""
    table = pd.read_csv(path)
    basins = gpd.GeoDataFrame(
        {"basin_name": table["MAJ_NAME"]},
        geometry=gpd.GeoSeries.from_wkt(table["WKT"]).make_valid(),
        crs="EPSG:4326",
    )
    basins = basins[basins["basin_name"].notna()]
    return basins.dissolve(by="basin_name", as_index=False)


def basin_features(basins: gpd.GeoDataFrame, provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the dominant basin, its share and the Mekong share per province."""
    pieces = gpd.overlay(
        provinces[["province_code", "geometry"]].to_crs(EQUAL_AREA_CRS),
        basins.to_crs(EQUAL_AREA_CRS),
        how="intersection",
        keep_geom_type=True,
    )
    pieces["area"] = pieces.area
    share = pieces.pivot_table(index="province_code", columns="basin_name", values="area", aggfunc="sum")
    province_area = provinces.to_crs(EQUAL_AREA_CRS).set_index("province_code").area
    share = share.div(province_area, axis=0).reindex(provinces["province_code"]).fillna(0)

    return pd.DataFrame(
        {
            "province_code": share.index,
            "basin_main": share.idxmax(axis=1).to_numpy(),
            "basin_main_share": share.max(axis=1).to_numpy(),
            "basin_mekong_share": share.get("Mekong", pd.Series(0.0, index=share.index)).to_numpy(),
        }
    )


def build_static_features(provinces: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the static feature table for the modelling provinces."""
    area = provinces.to_crs(EQUAL_AREA_CRS).area / 1e6
    table = pd.DataFrame({"province_code": provinces["province_code"], "area_km2": area.to_numpy()})
    table = table.merge(terrain_features(DEM, FLOW_ACC, provinces), on="province_code", validate="one_to_one")
    table = table.merge(basin_features(load_basins(), provinces), on="province_code", validate="one_to_one")
    logger.info("Static: %d provinces, %d columns.", len(table), table.shape[1])
    return table.sort_values("province_code", ignore_index=True)
