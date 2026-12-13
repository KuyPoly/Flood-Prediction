"""Province boundaries dissolved to the 24 modelling provinces."""

import logging
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd

from flood_prediction.config import DATA, load_provinces_table

logger = logging.getLogger(__name__)

PROVINCE_BOUNDARIES = DATA / "CambodiaProvinceBoundaries.geojson"

# Common alternative spellings, in normalised form, mapped to the spelling in
# configs/provinces.csv.
NAME_ALIASES = {
    "otdarmeanchey": "oddarmeanchey",
    "ratanakiri": "ratanakkiri",
    "rattanakiri": "ratanakkiri",
    "mondolkiri": "mondulkiri",
    "sihanoukville": "preahsihanouk",
    "krongpreahsihanouk": "preahsihanouk",
    "tbongkhmum": "tboungkhmum",
    "batdambang": "battambang",
    "pouthisat": "pursat",
    "kracheh": "kratie",
    "stoengtreng": "stungtreng",
    "krongkep": "kep",
    "krongpailin": "pailin",
    "phnompenhcapital": "phnompenh",
}

MIN_CODE_MATCHES = 20


def _normalise_names(names: pd.Series) -> pd.Series:
    cleaned = names.astype("string").str.lower().str.replace(r"[^a-z]", "", regex=True)
    return cleaned.replace(NAME_ALIASES)


def _as_province_code(value) -> str | None:
    """Turn "KH01", "kh1", "01", 1 or 1.0 into "KH01"; anything else into None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    match = re.fullmatch(r"(?:KH)?0*(\d{1,2})(?:\.0+)?", text)
    return f"KH{int(match.group(1)):02d}" if match else None


def _match_codes(boundaries: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """Return the source province code for each feature, or null when unmatched.

    Uses the attribute column whose values best match ``province_code``. When no
    column matches at least ``MIN_CODE_MATCHES`` provinces, falls back to the
    column whose values best match ``province_name``.
    """
    known_codes = set(table["province_code"])
    by_name = dict(zip(_normalise_names(table["province_name"]), table["province_code"]))
    columns = [c for c in boundaries.columns if c != boundaries.geometry.name]

    def code_matches(column):
        codes = boundaries[column].map(_as_province_code)
        return codes.where(codes.isin(known_codes))

    def name_matches(column):
        return _normalise_names(boundaries[column]).map(by_name)

    for matcher, kind in ((code_matches, "code"), (name_matches, "name")):
        candidates = {column: matcher(column) for column in columns}
        if not candidates:
            break
        column = max(candidates, key=lambda c: candidates[c].nunique())
        if candidates[column].nunique() >= MIN_CODE_MATCHES:
            logger.info("Boundaries: matched provinces on %s column %r.", kind, column)
            return candidates[column]

    raise ValueError(
        "No boundary attribute matches the province codes or names in "
        f"configs/provinces.csv. Columns: {columns}"
    )


def load_provinces(
    path: str | Path = PROVINCE_BOUNDARIES, table: pd.DataFrame | None = None
) -> gpd.GeoDataFrame:
    """Return the 24 modelling provinces as a GeoDataFrame in EPSG:4326.

    Each boundary feature is matched to ``configs/provinces.csv`` by province
    code (or by name when the file has no code column), then provinces listed
    in ``merged_into`` are dissolved into their target, so Tboung Khmum (KH25)
    becomes part of Kampong Cham (KH03). Invalid geometries are repaired.

    Columns: ``province_code``, ``province_name`` (of the modelling province)
    and ``geometry``, sorted by ``province_code``. Raises ``ValueError`` if a
    feature cannot be matched or a modelling province has no boundary.
    """
    table = load_provinces_table() if table is None else table
    boundaries = gpd.read_file(path)
    if boundaries.crs is None:
        logger.warning("Boundaries: no CRS in %s, assuming EPSG:4326.", path)
        boundaries = boundaries.set_crs("EPSG:4326")
    boundaries = boundaries.to_crs("EPSG:4326")

    source_code = _match_codes(boundaries, table)
    unmatched = boundaries[source_code.isna()]
    if len(unmatched):
        rows = unmatched.drop(columns=boundaries.geometry.name).to_dict("records")
        raise ValueError(f"Boundary features with no province in provinces.csv: {rows}")

    target = dict(zip(table["province_code"], table["merged_into"].fillna(table["province_code"])))
    names = dict(zip(table["province_code"], table["province_name"]))

    features = gpd.GeoDataFrame(
        {"province_code": source_code.map(target)},
        geometry=boundaries.geometry.make_valid(),
        crs=boundaries.crs,
    )
    provinces = features.dissolve(by="province_code", as_index=False)
    provinces["geometry"] = provinces.geometry.make_valid()
    provinces.insert(1, "province_name", provinces["province_code"].map(names))

    expected = set(target.values())
    missing = expected - set(provinces["province_code"])
    if missing:
        raise ValueError(f"No boundary for modelling provinces: {sorted(missing)}")

    logger.info(
        "Boundaries: %d features dissolved into %d modelling provinces.",
        len(boundaries),
        len(provinces),
    )
    return provinces.sort_values("province_code", ignore_index=True)
