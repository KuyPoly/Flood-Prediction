import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from flood_prediction.config import load_provinces_table
from flood_prediction.data.boundaries import load_provinces

TABLE = load_provinces_table()


def _square(i: int) -> Polygon:
    return box(102 + i * 0.1, 11, 102.1 + i * 0.1, 11.1)


def _write(tmp_path, records, crs="EPSG:4326"):
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    path = tmp_path / "provinces.geojson"
    frame.to_file(path, driver="GeoJSON")
    return path


def _boundaries(code_key="ADM1_PCODE", name_key="ADM1_EN"):
    """One square per source province, with KH25 touching KH03."""
    records = []
    for i, row in enumerate(TABLE.itertuples()):
        records.append(
            {code_key: row.province_code, name_key: row.province_name, "geometry": _square(i)}
        )
    records[-1]["geometry"] = box(102.3, 11, 102.4, 11.1)  # next to KH03 (i = 2)
    return records


def test_merges_to_24_provinces_in_wgs84(tmp_path):
    provinces = load_provinces(_write(tmp_path, _boundaries()))

    assert provinces.crs.to_epsg() == 4326
    assert len(provinces) == 24
    assert provinces["province_code"].is_unique
    assert "KH25" not in set(provinces["province_code"])
    assert provinces.geometry.is_valid.all()
    assert list(provinces.columns) == ["province_code", "province_name", "geometry"]


def test_tboung_khmum_is_dissolved_into_kampong_cham(tmp_path):
    provinces = load_provinces(_write(tmp_path, _boundaries())).set_index("province_code")

    kampong_cham = provinces.loc["KH03"]
    assert kampong_cham["province_name"] == "Kampong Cham"
    assert kampong_cham.geometry.contains(box(102.35, 11.05, 102.36, 11.06).centroid)
    assert kampong_cham.geometry.area == pytest.approx(0.02)


def test_numeric_codes_are_recognised(tmp_path):
    records = _boundaries(code_key="pro_code")
    for record in records:
        record["pro_code"] = int(record["pro_code"][2:])
    provinces = load_provinces(_write(tmp_path, records))

    assert len(provinces) == 24


def test_falls_back_to_names_when_no_code_column(tmp_path):
    records = [{"name": r["ADM1_EN"], "geometry": r["geometry"]} for r in _boundaries()]
    records[16]["name"] = "Siem Reap"  # table spells it "Siemreap"
    provinces = load_provinces(_write(tmp_path, records))

    assert len(provinces) == 24
    assert "KH17" in set(provinces["province_code"])


def test_reprojects_to_wgs84(tmp_path):
    frame = gpd.GeoDataFrame(_boundaries(), geometry="geometry", crs="EPSG:4326")
    path = _write(tmp_path, frame.to_crs("EPSG:32648").to_dict("records"), crs="EPSG:32648")
    provinces = load_provinces(path)

    assert provinces.crs.to_epsg() == 4326
    assert provinces.total_bounds == pytest.approx(frame.total_bounds, abs=1e-6)


def test_invalid_geometry_is_repaired(tmp_path):
    records = _boundaries()
    x, y = 102.0, 11.0  # bow-tie polygon, invalid
    records[0]["geometry"] = Polygon([(x, y), (x + 0.1, y + 0.1), (x + 0.1, y), (x, y + 0.1)])
    provinces = load_provinces(_write(tmp_path, records))

    assert provinces.geometry.is_valid.all()


def test_unmatched_feature_raises(tmp_path):
    records = _boundaries()
    records[0]["ADM1_PCODE"] = "XX99"
    records[0]["ADM1_EN"] = "Atlantis"
    with pytest.raises(ValueError, match="Atlantis"):
        load_provinces(_write(tmp_path, records))
