import pandas as pd

from flood_prediction.config import load_provinces_table
from flood_prediction.data.camdi import (
    COUNT_COLUMNS,
    TEXT_COLUMNS,
    load_camdi_events,
    map_to_province,
)

HEADER = ["Serial", "Event", "Date (YMD)", "Comments"] + [
    name for name in [*TEXT_COLUMNS, *COUNT_COLUMNS] if name != "Serial"
]


def make_row(date="2011/9/5", event="FLOOD", comment="", province="06"):
    values = {
        "Serial": "Fl1",
        "Event": event,
        "Date (YMD)": date,
        "Comments": comment,
        "Code Province": province,
    }
    return "\t".join(values.get(name, "") for name in HEADER)


def load(tmp_path, *lines):
    path = tmp_path / "report.xls"
    path.write_text("\n" + "\n".join(["\t".join(HEADER), *lines]) + "\n", encoding="utf-8")
    return load_camdi_events(path)


def test_dates_are_parsed_and_unknown_day_is_kept(tmp_path):
    events = load(tmp_path, make_row("2011/9/5"), make_row("2011/9/0"))

    assert events["year"].tolist() == [2011, 2011]
    assert events["month"].tolist() == [9, 9]
    assert events["day"].iloc[0] == 5
    assert events["day"].isna().tolist() == [False, True]


def test_negative_day_is_treated_as_unknown(tmp_path):
    events = load(tmp_path, make_row("2007/9/-6"))

    assert events["month"].tolist() == [9]
    assert events["day"].isna().all()


def test_invalid_year_month_and_other_events_are_dropped(tmp_path):
    events = load(
        tmp_path,
        make_row("1995/9/5"),
        make_row("2021/9/5"),
        make_row("2011/0/5"),
        make_row("not a date"),
        make_row(event="DROUGHT"),
        make_row(),
    )

    assert len(events) == 1


def test_province_code_keeps_leading_zero(tmp_path):
    assert load(tmp_path, make_row())["camdi_province_code"].tolist() == ["06"]


def test_record_split_by_comment_line_breaks_is_rejoined(tmp_path):
    full = make_row(comment="END", province="07")
    head, tail = full.split("END")

    events = load(tmp_path, head + "Dam broke.", "Pipe damaged", "", "FLOOD" + tail)

    assert events["camdi_province_code"].tolist() == ["07"]


def make_events(*locations):
    columns = ["camdi_province_code", "province_name", "district_code"]
    return pd.DataFrame(locations, columns=columns, dtype="str")


def test_events_map_by_code_then_name_then_district(tmp_path):
    events = make_events(
        ("06", None, None),
        (None, "Otdar Meanchey", None),
        (None, "Tboung Khmum", None),
        (None, None, "0804"),
        ("99", "Nowhere", None),
    )
    report = tmp_path / "unmapped.csv"

    mapped = map_to_province(events, load_provinces_table(), report)

    assert mapped["province_code"].iloc[:4].tolist() == ["KH06", "KH22", "KH03", "KH08"]
    assert pd.isna(mapped["province_code"].iloc[4])
    assert len(pd.read_csv(report)) == 1


def test_provinces_table_has_24_modelling_provinces():
    provinces = load_provinces_table()

    assert len(provinces) == 25
    assert provinces["merged_into"].fillna(provinces["province_code"]).nunique() == 24
