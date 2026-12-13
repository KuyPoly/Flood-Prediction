"""Write data/processed/env_province_month.parquet from ERA5-Land and GloFAS."""

import logging

from flood_prediction.config import PROCESSED
from flood_prediction.data.boundaries import load_provinces
from flood_prediction.data.era5 import load_era5_province_month
from flood_prediction.data.glofas import load_glofas_province_month


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    provinces = load_provinces()
    era5 = load_era5_province_month(provinces)
    glofas = load_glofas_province_month(provinces)
    env = era5.merge(glofas, on=["province_code", "month"], how="outer", validate="one_to_one")
    env = env.sort_values(["province_code", "month"], ignore_index=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / "env_province_month.parquet"
    env.to_parquet(path, index=False)
    logging.info("Wrote %d rows and %d columns to %s.", len(env), env.shape[1], path)


if __name__ == "__main__":
    main()
