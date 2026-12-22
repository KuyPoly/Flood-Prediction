"""Build every processed table, ending with province_month.parquet.

Existing label, environment and static tables are reused; pass --force to
rebuild them from the raw inputs.
"""

import argparse
import logging

import build_env
import build_labels
import build_static

from flood_prediction.config import PROCESSED
from flood_prediction.features.build import DATASET, build_dataset
from flood_prediction.visualization.figures import (
    PROVINCE_SHAPES,
    write_province_shapes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the input tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for name, script in (
        ("labels_province_month", build_labels),
        ("env_province_month", build_env),
        ("static_province", build_static),
    ):
        if args.force or not (PROCESSED / f"{name}.parquet").exists():
            script.main()

    if args.force or not PROVINCE_SHAPES.exists():
        write_province_shapes()
        logging.info("Wrote simplified province shapes for the maps to %s.", PROVINCE_SHAPES)

    df = build_dataset()
    logging.info("Wrote %d rows and %d columns to %s.", len(df), df.shape[1], DATASET)


if __name__ == "__main__":
    main()
