"""Assemble the model-ready province-month table."""

import pandas as pd

from flood_prediction.config import PROCESSED, load_provinces_table, load_split
from flood_prediction.features.temporal import add_lags, add_rolling, add_season

DATASET = PROCESSED / "province_month.parquet"

# Monthly environment columns that are lagged. The same-month values stay in the
# table for reference but are never features.
LAGGED = [
    "era5_precip_mm",
    "era5_runoff_mm",
    "era5_soil_moisture_l1",
    "era5_temp_c",
    "glofas_dis_max_mean",
    "glofas_dis_max_max",
    "glofas_rowe_mean",
]
ROLLED_MEAN = ["glofas_dis_max_mean", "glofas_rowe_mean"]
ROLLED_SUM = ["era5_precip_mm", "era5_runoff_mm"]
LAGS = (1, 2, 3)
STATIC = [
    "area_km2",
    "elev_mean",
    "elev_std",
    "elev_low_share",
    "flowacc_log_max",
    "flowacc_log_mean",
    "basin_mekong_share",
]
# Valid-cell and valid-day counts, lagged like the features they describe.
COVERAGE = ["era5_valid_cells", "glofas_dis_valid_days", "glofas_rowe_valid_days"]
# A forecast needs at least this share of days with GloFAS values in each of the
# months M-1 to M-3. Below it the lagged and rolling features are not trusted.
MIN_GLOFAS_SHARE = 0.8

LAG_COLUMNS = [f"{col}_lag{k}" for col in LAGGED for k in LAGS]
ROLLING_COLUMNS = [f"{col}_roll3_mean" for col in ROLLED_MEAN] + [
    f"{col}_roll3_sum" for col in ROLLED_SUM
]
FEATURE_COLUMNS = LAG_COLUMNS + ROLLING_COLUMNS + STATIC + ["month_sin", "month_cos"]


def assign_split(months: pd.Series, split: dict) -> pd.Series:
    """Label each month ``train``, ``test`` or ``unscored`` from split.yaml."""
    result = pd.Series(pd.NA, index=months.index, dtype="string")
    for name in ("train", "test"):
        start, end = (pd.Timestamp(value) for value in split[name])
        result[months.between(start, end)] = name
    result[months >= pd.Timestamp(split["unscored_from"])] = "unscored"
    if result.isna().any():
        raise ValueError("Some months fall outside the split in configs/split.yaml.")
    return result


def assemble(
    labels: pd.DataFrame, env: pd.DataFrame, static: pd.DataFrame, split: dict
) -> pd.DataFrame:
    """Join the three input tables and add features that use months up to M-1."""
    df = labels.merge(env, on=["province_code", "month"], how="left", validate="one_to_one")
    df = df.merge(static, on="province_code", how="left", validate="many_to_one")
    df = add_lags(df, LAGGED, LAGS)
    df = add_lags(df, COVERAGE, LAGS)
    df = add_rolling(df, ROLLED_MEAN, how="mean")
    df = add_rolling(df, ROLLED_SUM, how="sum")
    df = add_season(df)
    df["has_full_history"] = df[LAG_COLUMNS + ROLLING_COLUMNS].notna().all(axis=1)
    df["split"] = assign_split(df["month"], split)
    df = mask_unreliable_labels(df, split.get("unreliable_label_years", []))
    return df


def mask_unreliable_labels(df: pd.DataFrame, years) -> pd.DataFrame:
    """Set ``reported_flood`` to null in years whose CamDi zeros are not trusted.

    ``n_reports`` is kept, so the reports are still visible in EDA and the app.
    """
    df = df.copy()
    unreliable = df["month"].dt.year.isin([int(year) for year in years])
    df["reported_flood"] = df["reported_flood"].astype("Int8").mask(unreliable)
    return df


def coverage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Worst input coverage over months M-1 to M-3 for each row, and its status.

    Returns ``era5_valid_cells`` (fewest valid cells), ``glofas_dis_share`` and
    ``glofas_rowe_share`` (smallest share of days with a value), and ``status``:
    ``complete``, ``partial`` (some days missing, still scored) or
    ``insufficient`` (missing month, no ERA5 cell, or GloFAS share below
    ``MIN_GLOFAS_SHARE``; not scored).
    """
    out = pd.DataFrame(index=df.index)
    out["era5_valid_cells"] = df[[f"era5_valid_cells_lag{k}" for k in LAGS]].min(axis=1, skipna=False)
    for name in ("glofas_dis", "glofas_rowe"):
        shares = [
            df[f"{name}_valid_days_lag{k}"] / (df["month"] - pd.DateOffset(months=k)).dt.days_in_month
            for k in LAGS
        ]
        out[f"{name}_share"] = pd.concat(shares, axis=1).min(axis=1, skipna=False)

    shares = out[["glofas_dis_share", "glofas_rowe_share"]]
    out["status"] = "complete"
    out.loc[(shares < 1).any(axis=1), "status"] = "partial"
    insufficient = (
        shares.isna().any(axis=1)
        | out["era5_valid_cells"].isna()
        | (out["era5_valid_cells"] <= 0)
        | (shares < MIN_GLOFAS_SHARE).any(axis=1)
    )
    out.loc[insufficient, "status"] = "insufficient"
    return out


def build_dataset() -> pd.DataFrame:
    """Read the processed inputs, assemble them and write province_month.parquet."""
    labels = pd.read_parquet(PROCESSED / "labels_province_month.parquet")
    env = pd.read_parquet(PROCESSED / "env_province_month.parquet")
    static = pd.read_parquet(PROCESSED / "static_province.parquet")
    df = assemble(labels, env, static, load_split())

    names = load_provinces_table().set_index("province_code")["province_name"]
    df.insert(1, "province_name", df["province_code"].map(names))
    df.to_parquet(DATASET, index=False)
    return df
