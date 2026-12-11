"""Province-month flood labels from mapped CamDi events."""

import pandas as pd

FIRST_MONTH = "1996-01-01"
LAST_MONTH = "2025-12-01"
LAST_LABELLED_MONTH = "2020-12-01"


def build_labels(events: pd.DataFrame, provinces: pd.DataFrame) -> pd.DataFrame:
    """Return one row per modelling province and month, 1996-01 to 2025-12.

    ``events`` needs ``province_code``, ``year`` and ``month``, as returned by
    ``map_to_province``. Unmapped events are not counted. ``reported_flood`` is
    1 when CamDi has a report, 0 when it has none, and null after 2020. A zero
    means no report, which is not proof that there was no flood.
    """
    codes = provinces["merged_into"].fillna(provinces["province_code"])
    months = pd.date_range(FIRST_MONTH, LAST_MONTH, freq="MS")
    grid = pd.MultiIndex.from_product(
        [sorted(codes.unique()), months], names=["province_code", "month"]
    )

    event_month = pd.to_datetime(
        pd.DataFrame({"year": events["year"], "month": events["month"], "day": 1})
    )
    counts = events.groupby(["province_code", event_month.rename("month")]).size()

    labels = counts.reindex(grid, fill_value=0).rename("n_reports").reset_index()
    labelled = labels["month"] <= LAST_LABELLED_MONTH
    labels["n_reports"] = labels["n_reports"].astype("Int64").where(labelled)
    labels["reported_flood"] = (labels["n_reports"] >= 1).astype("Int8")
    return labels
