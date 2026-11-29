#!/usr/bin/env python3
"""
Batch-download GloFAS historical (Copernicus EWDS) in 6-month pieces, then combine them.

Request fields were copied from the dataset page's "Show API request code".

Setup: %USERPROFILE%\\.cdsapirc  (url: https://ewds.climate.copernicus.eu/api / key: <token>),
       licence accepted on the dataset page, and:  pip install cdsapi xarray netCDF4

Usage:
  python scripts/download_glofas_batches.py download
  python scripts/download_glofas_batches.py combine
  python scripts/download_glofas_batches.py all

Output: ./data/source/glofas_batches/YYYY_H1|H2/*.nc (one folder per 6-month batch)
"""
import sys, time, zipfile, glob, shutil
from pathlib import Path

START_YEAR, END_YEAR = 2017, 2025
AREA = [14.8, 102.3, 9.9, 107.7]          # N, W, S, E  (Cambodia / ERA5-Land box)
SOURCE_DIR = Path(__file__).resolve().parents[1] / "data" / "source"
OUT_DIR = SOURCE_DIR / "glofas_batches"
COMBINED = SOURCE_DIR / "glofas_combined.nc"
MAX_RETRIES = 4
HALVES = {"H1": [f"{m:02d}" for m in range(1, 7)], "H2": [f"{m:02d}" for m in range(7, 13)]}

REQUEST_BASE = {
    "system_version": ["version_4_0"],
    "hydrological_model": ["lisflood"],
    "product_type": ["consolidated"],
    "timespan": ["time_mean"],
    "variable": [
        "average_river_discharge_in_the_last_24_hours",
        "runoff_water_equivalent",
    ],
    "day": [f"{d:02d}" for d in range(1, 32)],
    "data_format": "netcdf",
    "download_format": "zip",
    "area": AREA,
}


def download():
    import cdsapi
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    failed = []
    for year in range(START_YEAR, END_YEAR + 1):
        for half, months in HALVES.items():
            folder = OUT_DIR / f"{year}_{half}"
            if folder.exists() and list(folder.glob("*.nc")):
                print(f"[skip] {year} {half}")
                continue
            req = dict(REQUEST_BASE, year=[str(year)], month=months)
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    print(f"[get ] {year} {half} (attempt {attempt})", flush=True)
                    zpath = OUT_DIR / f"{year}_{half}.zip"
                    client.retrieve("cems-glofas-historical", req).download(str(zpath))
                    folder.mkdir(exist_ok=True)
                    with zipfile.ZipFile(zpath) as z:
                        z.extractall(folder)
                    zpath.unlink()
                    break
                except Exception as e:
                    print(f"[fail] {year} {half}: {e}")
                    if "400" in str(e) or "invalid request" in str(e).lower():
                        sys.exit("Invalid request - compare REQUEST_BASE with the page's API request.")
                    if "too large" in str(e).lower() or "cost" in str(e).lower():
                        sys.exit("Request too large - split into smaller batches (e.g. 3 months).")
                    time.sleep(30 * attempt)
            else:
                failed.append(f"{year}_{half}")
    print("Failed batches:", failed or "none")


def combine():
    import xarray as xr
    files = sorted(glob.glob(str(OUT_DIR / "*" / "*.nc")))
    if not files:
        sys.exit("No batch files found.")
    groups = {}
    for f in files:
        ds = xr.open_dataset(f)
        groups.setdefault(tuple(sorted(ds.data_vars)), []).append(ds)
    parts = []
    for key, dss in groups.items():
        tname = "valid_time" if "valid_time" in dss[0].dims else "time"
        d = xr.concat(dss, dim=tname).sortby(tname)
        _, idx = __import__("numpy").unique(d[tname].values, return_index=True)
        d = d.isel({tname: idx})
        print(f"variables {key}: {d.sizes[tname]} time steps, {str(d[tname].values[0])[:10]} -> {str(d[tname].values[-1])[:10]}")
        parts.append(d)
    out = xr.merge(parts)
    out.to_netcdf(COMBINED, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    print("Wrote", COMBINED)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("download", "all"):
        download()
    if cmd in ("combine", "all"):
        combine()
