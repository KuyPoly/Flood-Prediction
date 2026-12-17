"""Write forecasts to outputs/predictions/province_month_forecasts.csv.

Months already in the file are replaced. Use --through for a range of months.
"""

import argparse
import logging

import joblib
import pandas as pd

from flood_prediction.features.build import DATASET
from flood_prediction.models.inference import FORECASTS, MODEL, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-month", required=True, help="YYYY-MM")
    parser.add_argument("--through", help="last month of a range, YYYY-MM")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    months = pd.period_range(args.target_month, args.through or args.target_month, freq="M")
    if months.empty:
        parser.error("--through is before --target-month")
    data = pd.read_parquet(DATASET)
    model = joblib.load(MODEL)["model"]
    table = pd.concat([predict(str(m), data, model) for m in months], ignore_index=True)

    if FORECASTS.exists():
        old = pd.read_csv(FORECASTS, dtype={"observed_reported_flood": "Int8"})
        old = old[~old["target_month"].isin(table["target_month"])]
        if not old.empty:
            table = pd.concat([old, table], ignore_index=True)
    table = table.sort_values(["target_month", "province_code"], ignore_index=True)

    FORECASTS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(FORECASTS, index=False)
    logging.info(
        "Wrote %d forecasts for %d months to %s (%d unavailable).",
        len(table), table["target_month"].nunique(), FORECASTS,
        int(table["reported_flood_score"].isna().sum()),
    )


if __name__ == "__main__":
    main()
