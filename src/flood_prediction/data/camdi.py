"""Parse CamDi disaster reports (DI_report*.xls, which is tab-separated text)."""

import csv
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# CamDi spellings that differ from the boundary file, in normalised form.
NAME_ALIASES = {"otdarmeanchey": "oddarmeanchey"}

# Source column -> output column.
TEXT_COLUMNS = {
    "Serial": "serial",
    "Code Province": "camdi_province_code",
    "Province": "province_name",
    "Code District": "district_code",
    "District": "district_name",
    "Code Commune": "commune_code",
    "Commune": "commune_name",
}
COUNT_COLUMNS = {
    "Deaths": "deaths",
    "Directly affected": "directly_affected",
    "Indirectly Affected": "indirectly_affected",
    "Houses Destroyed": "houses_destroyed",
    "Houses Damaged": "houses_damaged",
}


def _read_records(path: Path) -> tuple[list[str], list[list[str]], int]:
    """Return the header, the complete records and the count of unrepairable ones.

    Some comments contain line breaks that split a record: the first line stops
    inside the comment, and a later line holds the rest of the comment followed
    by the remaining fields. Those pieces are joined back together.
    """
    with open(path, encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t")
        header = [name.replace("&quot;", "").strip() for name in next(filter(None, rows))]
        width = len(header)
        event_at = header.index("Event")

        records, unrepaired = [], 0
        head, fragments = None, []
        for row in rows:
            if len(row) == width:
                unrepaired += head is not None
                records.append(row)
                head = None
            elif len(row) > event_at and row[event_at].strip() == "FLOOD":
                unrepaired += head is not None
                head, fragments = row, []
            elif head is not None and len(row) <= 1:
                fragments.extend(row)
            elif head is not None:
                comment = " ".join([head[-1], *fragments, row[0]])
                joined = [*head[:-1], comment, *row[1:]]
                if len(joined) == width:
                    records.append(joined)
                else:
                    unrepaired += 1
                head = None
            elif row:
                unrepaired += 1
        unrepaired += head is not None

    return header, records, unrepaired


def load_camdi_events(path: str | Path) -> pd.DataFrame:
    """Load flood events from a CamDi export.

    Only rows whose ``Event`` is ``FLOOD`` are kept. ``day`` is null when the
    source gives 0, a negative number or an impossible date. Rows without a valid year (1996-2020)
    or month are dropped. Location codes stay as text, so "06" keeps its zero.
    Rows that look alike are kept, because CamDi has one data card per report.
    """
    header, records, unrepaired = _read_records(Path(path))
    raw = pd.DataFrame(records, columns=header).apply(lambda column: column.str.strip())

    parts = raw["Date (YMD)"].str.extract(r"^(\d{4})/(\d{1,2})/(-?\d{1,2})$")
    year, month, day = (pd.to_numeric(parts[i]).astype("Int64") for i in range(3))

    is_flood = raw["Event"].str.upper() == "FLOOD"
    good_year = year.between(1996, 2020).fillna(False).astype(bool)
    good_month = month.between(1, 12).fillna(False).astype(bool)
    keep = is_flood & good_year & good_month

    events = raw.loc[keep, list(TEXT_COLUMNS)].rename(columns=TEXT_COLUMNS)
    events = events.replace("", pd.NA)

    valid_date = pd.to_datetime(
        pd.DataFrame({"year": year[keep], "month": month[keep], "day": day[keep]}),
        errors="coerce",
    ).notna()
    events.insert(1, "year", year[keep])
    events.insert(2, "month", month[keep])
    events.insert(3, "day", day[keep].where(valid_date))

    for source, name in COUNT_COLUMNS.items():
        events[name] = pd.to_numeric(raw.loc[keep, source], errors="coerce")

    events = events.reset_index(drop=True)

    logger.info(
        "CamDi: %d records, %d kept. Dropped: %d unrepairable lines, "
        "%d not FLOOD, %d invalid year, %d invalid month.",
        len(records) + unrepaired,
        len(events),
        unrepaired,
        (~is_flood).sum(),
        (is_flood & ~good_year).sum(),
        (is_flood & good_year & ~good_month).sum(),
    )
    if len(events):
        months = events["year"] * 100 + events["month"]
        logger.info(
            "CamDi: events from %s-%s to %s-%s, %d with unknown day.",
            *divmod(int(months.min()), 100),
            *divmod(int(months.max()), 100),
            events["day"].isna().sum(),
        )
    return events


def _normalise(names: pd.Series) -> pd.Series:
    """Lowercase names without spaces or hyphens, with known variants unified."""
    return names.str.lower().str.replace(r"[\s-]", "", regex=True).replace(NAME_ALIASES)


def map_to_province(
    events: pd.DataFrame,
    provinces: pd.DataFrame,
    unmapped_path: str | Path | None = None,
) -> pd.DataFrame:
    """Add the modelling ``province_code`` to CamDi events.

    Each event is matched on its CamDi province code, then on its province name,
    then on the province part (first two digits) of its district code. Merged
    provinces take the code in ``merged_into``. Events that match nothing keep a
    null ``province_code`` and are written to ``unmapped_path`` with a reason.
    """
    target = provinces["merged_into"].fillna(provinces["province_code"])
    has_code = provinces["camdi_province_code"].notna()
    by_code = dict(zip(provinces.loc[has_code, "camdi_province_code"], target[has_code]))
    by_name = dict(zip(_normalise(provinces["province_name"]), target))

    mapped = events.copy()
    mapped["province_code"] = (
        events["camdi_province_code"]
        .map(by_code)
        .fillna(_normalise(events["province_name"].astype("string")).map(by_name))
        .fillna(events["district_code"].str[:2].map(by_code))
    )

    unmapped = mapped[mapped["province_code"].isna()].drop(columns="province_code")
    unmapped = unmapped.assign(
        reason="no match on province code, province name or district code"
    )
    if unmapped_path is not None:
        Path(unmapped_path).parent.mkdir(parents=True, exist_ok=True)
        unmapped.to_csv(unmapped_path, index=False)
    logger.info(
        "CamDi: %d of %d events unmapped (%.2f%%).",
        len(unmapped),
        len(events),
        100 * len(unmapped) / max(len(events), 1),
    )
    return mapped
