"""Check that the local inputs for the Cambodia flood project are available."""

from pathlib import Path
from zipfile import ZipFile

from netCDF4 import Dataset, num2date


DATA = Path(__file__).resolve().parents[1] / "data"
GLOFAS = "glofas_combined_1996-2025.nc"
ARCHIVES = {
    "era5_land_1996-2025.zip": "data_stream-moda.nc",
    "hyd_as_acc_15s.zip": "hyd_as_acc_15s.tif",
    "hyd_as_dem_15s.zip": "hyd_as_dem_15s.tif",
    "hyd_as_dir_15s.zip": "hyd_as_dir_15s.tif",
}
REQUIRED = (
    GLOFAS,
    *ARCHIVES,
    "DI_report73310.xls",
    "CambodiaProvinceBoundaries.geojson",
    "CambodiaDistrictBoundaries.geojson",
    "CambodiaCommuneBoundaries.geojson",
    "hydrobasin_l3_mekong.csv",
)


def main():
    missing = [name for name in REQUIRED if not (DATA / name).is_file()]
    if missing:
        raise SystemExit(f"Missing inputs in {DATA}: {', '.join(missing)}")

    for archive, member in ARCHIVES.items():
        with ZipFile(DATA / archive) as source:
            if not any(Path(name).name == member for name in source.namelist()):
                raise SystemExit(f"{archive} is missing {member}.")

    with Dataset(DATA / GLOFAS) as source:
        dates = source["date"]
        first, last = num2date(dates[[0, -1]], dates.units, dates.calendar)
        print(f"GloFAS: {len(dates):,} daily slots, {first:%Y-%m-%d} to {last:%Y-%m-%d}")
        for name in ("avg_dis", "rowe"):
            variable = source[name]
            count = source.getncattr(f"{name}_missing_day_count")
            gaps = source.getncattr(f"{name}_missing_dates")
            print(f"  {variable.name}: {count} missing days ({gaps})")

    print(f"Found all {len(REQUIRED)} required inputs in {DATA}.")


if __name__ == "__main__":
    main()
