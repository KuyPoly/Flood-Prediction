"""Write data/processed/labels_province_month.parquet from the CamDi export."""

import logging

from flood_prediction.config import DATA, OUTPUTS, PROCESSED, load_provinces_table
from flood_prediction.data.camdi import load_camdi_events, map_to_province
from flood_prediction.features.labels import build_labels


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    provinces = load_provinces_table()
    events = map_to_province(
        load_camdi_events(DATA / "DI_report73310.xls"),
        provinces,
        OUTPUTS / "eda" / "camdi_unmapped.csv",
    )
    labels = build_labels(events, provinces)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / "labels_province_month.parquet"
    labels.to_parquet(path, index=False)
    positive = labels["reported_flood"].mean()
    logging.info("Wrote %d rows to %s (positive rate %.1f%%).", len(labels), path, 100 * positive)


if __name__ == "__main__":
    main()
