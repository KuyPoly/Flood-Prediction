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
# Valid-day and valid-cell counts of month M-1, reported as input coverage.
COVERAGE = ["era5_valid_cells", "glofas_dis_valid_days", "glofas_rowe_valid_days"]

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
    df = add_lags(df, COVERAGE, (1,))
    df = add_rolling(df, ROLLED_MEAN, how="mean")
    df = add_rolling(df, ROLLED_SUM, how="sum")
    df = add_season(df)
    df["has_full_history"] = df[LAG_COLUMNS + ROLLING_COLUMNS].notna().all(axis=1)
    df["split"] = assign_split(df["month"], split)
    return df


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
