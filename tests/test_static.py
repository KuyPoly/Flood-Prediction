import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from flood_prediction.data.static import (
    basin_features,
    load_basins,
    terrain_features,
)

RES = 0.01  # 10 x 10 raster covering 104.0-104.1°E, 11.0-11.1°N


def _raster(tmp_path, name, values, dtype, nodata):
    path = tmp_path / f"{name}.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=10, width=10, count=1, dtype=dtype,
        crs="EPSG:4326", transform=from_origin(104.0, 11.1, RES, RES), nodata=nodata,
    ) as dst:
        dst.write(values.astype(dtype), 1)
    return path


def _provinces():
    # West half and east half of the raster.
    return gpd.GeoDataFrame(
        {"province_code": ["KH01", "KH02"]},
        geometry=[box(104.0, 11.0, 104.05, 11.1), box(104.05, 11.0, 104.1, 11.1)],
        crs="EPSG:4326",
    )


def test_terrain_statistics_per_province(tmp_path):
    dem = np.full((10, 10), 50)
    dem[:, :5] = 5  # west half is low-lying
    dem[0, 5:] = 32767  # nodata row in the east
    dem[1, 5:] = 20
    acc = np.ones((10, 10))
    acc[4, 7] = 999  # main river cell in the east
    table = terrain_features(
        _raster(tmp_path, "dem", dem, "int16", 32767),
        _raster(tmp_path, "acc", acc, "uint32", 4294967295),
        _provinces(),
    ).set_index("province_code")

    west, east = table.loc["KH01"], table.loc["KH02"]
    assert west["elev_mean"] == pytest.approx(5)
    assert west["elev_std"] == pytest.approx(0)
    assert west["elev_low_share"] == pytest.approx(1.0)
    assert east["elev_mean"] == pytest.approx((20 + 8 * 50) / 9, rel=1e-3)  # nodata row skipped
    assert east["elev_low_share"] == pytest.approx(0.0)
    assert east["flowacc_log_max"] == pytest.approx(np.log1p(999))
    assert west["flowacc_log_max"] == pytest.approx(np.log1p(1))


def _basins_csv(tmp_path):
    rows = pd.DataFrame(
        {
            "WKT": [box(104.0, 11.0, 104.08, 11.1).wkt, box(104.08, 11.0, 104.2, 11.1).wkt,
                    box(104.08, 11.0, 104.2, 11.1).wkt],
            "MAJ_BAS": [5018, 5019, 0],
            "MAJ_NAME": ["Mekong", "Gulf of Thailand Coast", None],
        }
    )
    path = tmp_path / "basins.csv"
    rows.to_csv(path, index=False)
    return path


def test_unnamed_basins_are_dropped(tmp_path):
    basins = load_basins(_basins_csv(tmp_path))

    assert sorted(basins["basin_name"]) == ["Gulf of Thailand Coast", "Mekong"]


def test_dominant_basin_and_shares(tmp_path):
    table = basin_features(load_basins(_basins_csv(tmp_path)), _provinces()).set_index("province_code")

    assert table.loc["KH01", "basin_main"] == "Mekong"
    assert table.loc["KH01", "basin_mekong_share"] == pytest.approx(1.0, rel=1e-3)
    # East half: 104.05-104.08 Mekong, 104.08-104.1 Gulf of Thailand.
    assert table.loc["KH02", "basin_main"] == "Mekong"
    assert table.loc["KH02", "basin_main_share"] == pytest.approx(0.6, rel=1e-2)
    assert table.loc["KH02", "basin_mekong_share"] == pytest.approx(0.6, rel=1e-2)
