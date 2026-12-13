"""Write data/processed/static_province.parquet from HydroSHEDS and the basins."""

import logging

from flood_prediction.config import PROCESSED
from flood_prediction.data.boundaries import load_provinces
from flood_prediction.data.static import build_static_features


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    static = build_static_features(load_provinces())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / "static_province.parquet"
    static.to_parquet(path, index=False)
    logging.info("Wrote %d rows and %d columns to %s.", len(static), static.shape[1], path)


if __name__ == "__main__":
    main()
