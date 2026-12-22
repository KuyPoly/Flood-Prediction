import pandas as pd

from flood_prediction.config import load_provinces_table, load_split
from flood_prediction.features.build import (
    FEATURE_COLUMNS,
    LAGGED,
    assign_split,
    mask_unreliable_labels,
)
from flood_prediction.features.labels import build_labels


def test_splits_are_ordered_and_do_not_overlap():
    split = load_split()
    train = [pd.Timestamp(v) for v in split["train"]]
    test = [pd.Timestamp(v) for v in split["test"]]

    assert train[1] < test[0] <= test[1] < pd.Timestamp(split["unscored_from"])
    for start, end in split["validation_folds"]:
        assert train[0] < pd.Timestamp(start) < pd.Timestamp(end) <= train[1]


def test_every_month_gets_one_split():
    months = pd.Series(pd.to_datetime(["2015-12-01", "2016-01-01", "2020-12-01", "2021-01-01"]))

    assert assign_split(months, load_split()).tolist() == ["train", "test", "test", "unscored"]


def test_labels_are_null_after_2020():
    events = pd.DataFrame({"province_code": [], "year": [], "month": []})
    labels = build_labels(events, load_provinces_table())

    assert labels.loc[labels["month"] >= "2021-01-01", "reported_flood"].isna().all()


def test_same_month_values_are_not_features():
    assert not set(FEATURE_COLUMNS) & {*LAGGED, "reported_flood", "n_reports"}


def test_unreliable_years_lose_their_labels_but_keep_report_counts():
    df = pd.DataFrame({
        "month": pd.to_datetime(["2014-09-01", "2015-09-01", "2020-01-01"]),
        "n_reports": pd.array([0, 1, 0], dtype="Int64"),
        "reported_flood": pd.array([0, 1, 0], dtype="Int8"),
    })
    masked = mask_unreliable_labels(df, load_split()["unreliable_label_years"])
    assert masked["reported_flood"].tolist()[0] == 0
    assert masked["reported_flood"].isna().tolist() == [False, True, True]
    assert masked["n_reports"].tolist() == [0, 1, 0]
