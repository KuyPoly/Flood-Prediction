import pandas as pd

from flood_prediction.config import load_provinces_table
from flood_prediction.features.labels import build_labels


def test_grid_counts_and_nulls_after_2020():
    events = pd.DataFrame(
        {"province_code": ["KH03", "KH03"], "year": [2011, 2011], "month": [9, 9]}
    )

    labels = build_labels(events, load_provinces_table())
    rows = labels.set_index(["province_code", "month"])

    assert len(labels) == 24 * 360
    assert rows.loc[("KH03", "2011-09-01"), "n_reports"] == 2
    assert rows.loc[("KH03", "2011-09-01"), "reported_flood"] == 1
    assert rows.loc[("KH03", "2011-10-01"), "reported_flood"] == 0
    assert pd.isna(rows.loc[("KH03", "2021-01-01"), "reported_flood"])
    assert pd.isna(rows.loc[("KH03", "2021-01-01"), "n_reports"])
