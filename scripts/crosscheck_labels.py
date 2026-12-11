"""Compare parsed CamDi event counts with the summaries in data/reference/."""

import pandas as pd

from flood_prediction.config import DATA, OUTPUTS
from flood_prediction.data.camdi import load_camdi_events

THRESHOLD = 0.10

NOTES = """## Explanations

- DI_Stat713.xls matches the parsed events for every province.
- The two 1996-2021 summaries hold 4 more records, one each in 2014, 2018, 2019
  and 2021. They are probably later additions to CamDi that are not in the event
  export. The 2021 record is the only difference above 10%, and it falls after
  the labelled period.
- The summaries also show only 1 record in each of 2015 and 2020, so those gaps
  are in CamDi itself, not caused by the parser. Zeros in those years are likely
  missing reports rather than months without floods."""


def read_summary(name: str, key: str, count: str) -> pd.Series:
    """Return event counts by ``key`` from a CamDi summary spreadsheet."""
    table = pd.read_excel(
        DATA / "reference" / name, header=1, dtype={key: str}, engine="calamine"
    )
    table.columns = table.columns.str.strip()
    table = table[table[key].notna() & (table[key] != "TOTAL")]
    return table.set_index(key)[count].astype(int)


def compare(ours: pd.Series, reference: pd.Series) -> pd.DataFrame:
    table = pd.concat({"parsed": ours, "reference": reference}, axis=1)
    table = table.fillna(0).astype(int).sort_index()
    table["difference"] = table["parsed"] - table["reference"]
    base = table["reference"].where(table["reference"] > 0)
    table["flag"] = (table["difference"].abs() / base).fillna(1) > THRESHOLD
    table.loc[table["difference"] == 0, "flag"] = False
    return table


def markdown(table: pd.DataFrame, label: str) -> str:
    lines = [
        f"| {label} | Parsed | Reference | Difference | Above 10% |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for key, row in table.iterrows():
        flag = "yes" if row["flag"] else ""
        lines.append(
            f"| {key} | {row['parsed']} | {row['reference']} | {row['difference']} | {flag} |"
        )
    return "\n".join(lines)


def main() -> None:
    events = load_camdi_events(DATA / "DI_report73310.xls")
    by_province = events.groupby("province_name").size()
    by_year = events.groupby("year").size()
    by_year.index = by_year.index.astype(str)

    # The first summary shares the export's query; the other two run to 2021.
    sections = [
        ("DI_Stat713.xls", "Province", compare(by_province, read_summary("DI_Stat713.xls", "Province", "Code"))),
        ("spatial_distribution__1996-2021.xls", "Province", compare(by_province, read_summary("spatial_distribution__1996-2021.xls", "Province", "Code"))),
        ("temporal_behaviour__1996-2021.xls", "Year", compare(by_year, read_summary("temporal_behaviour__1996-2021.xls", "Year", "DataCards/Records"))),
    ]

    text = ["# CamDi label cross-check", f"Parsed flood events: {len(events)}.", NOTES]
    for name, label, table in sections:
        text += [
            f"## {name}",
            f"Totals: parsed {table['parsed'].sum()}, reference {table['reference'].sum()}. "
            f"Rows differing by more than 10%: {int(table['flag'].sum())}.",
            markdown(table, label),
        ]
        print(name, table["parsed"].sum(), table["reference"].sum())
        print(table[table["difference"] != 0].to_string())

    path = OUTPUTS / "eda" / "label_crosscheck.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
