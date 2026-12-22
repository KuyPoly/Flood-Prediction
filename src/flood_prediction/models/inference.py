"""One-month-ahead forecasts from the saved model and province_month.parquet.

``top_factors`` is a JSON list of ``{"feature", "contribution"}`` objects and
``input_coverage`` a JSON object with a ``status`` (complete, partial,
unavailable). ``app/gradio_app.py`` reads both.
"""

import json

import joblib
import numpy as np
import pandas as pd

from flood_prediction.config import OUTPUTS
from flood_prediction.features.build import DATASET, MIN_GLOFAS_SHARE, coverage_summary

MODEL = OUTPUTS / "models" / "model.joblib"
FORECASTS = OUTPUTS / "predictions" / "province_month_forecasts.csv"
COLUMNS = [
    "forecast_issued_at",
    "target_month",
    "province_code",
    "province_name",
    "reported_flood_score",
    "top_factors",
    "observed_reported_flood",
    "input_coverage",
]

_NAMES = {
    "era5_precip_mm": "rainfall",
    "era5_runoff_mm": "runoff",
    "era5_soil_moisture_l1": "soil moisture",
    "era5_temp_c": "temperature",
    "glofas_dis_max_mean": "discharge mean",
    "glofas_dis_max_max": "discharge max",
    "glofas_rowe_mean": "GloFAS runoff",
    "area_km2": "province area",
    "elev_mean": "mean elevation",
    "elev_std": "elevation spread",
    "elev_low_share": "low-lying share",
    "flowacc_log_max": "largest river size",
    "flowacc_log_mean": "mean flow accumulation",
    "basin_mekong_share": "Mekong basin share",
}


def feature_label(feature: str) -> str:
    """Turn a column name such as ``glofas_dis_max_max_lag1`` into readable text."""
    for source, name in _NAMES.items():
        if feature == source:
            return name
        suffix = feature.removeprefix(f"{source}_")
        if suffix.startswith("lag"):
            return f"{name} (t-{suffix.removeprefix('lag')})"
        if suffix.startswith("roll3"):
            return f"{name} 3-mo {'sum' if suffix.endswith('sum') else 'mean'}"
    return feature


def format_factors(contributions: pd.Series, top: int = 3) -> str:
    """JSON list of the ``top`` strongest signed contributions, strongest first."""
    season = [name for name in ("month_sin", "month_cos") if name in contributions.index]
    if season:
        # The two month columns are one input, so report their combined push.
        total = contributions[season].sum()
        contributions = contributions.drop(season)
        contributions["time of year"] = total
    strongest = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:top]
    return json.dumps(
        [{"feature": feature_label(name), "contribution": round(float(value), 3)} for name, value in strongest.items()]
    )


def _unavailable(reason: str, **details) -> str:
    return json.dumps({"status": "unavailable", "reason": reason, **details})


def _coverage(row: pd.Series) -> str:
    """JSON coverage of months M-1 to M-3 (the worst month for each input)."""

    def share(value):
        return None if pd.isna(value) else f"{value:.0%}"

    cells = row["era5_valid_cells"]
    details = {
        "era5_valid_cells": None if pd.isna(cells) else int(cells),
        "glofas_discharge_days": share(row["glofas_dis_share"]),
        "glofas_runoff_days": share(row["glofas_rowe_share"]),
    }
    if row["status"] == "insufficient":
        return _unavailable(
            "input coverage too low in months M-1 to M-3 (needs ERA5 cells and at least "
            f"{MIN_GLOFAS_SHARE:.0%} of days with GloFAS values)",
            **details,
        )
    return json.dumps({"status": row["status"], **details})


def predict(target_month, data: pd.DataFrame | None = None, model=None) -> pd.DataFrame:
    """Return the forecast for every province in ``target_month`` (e.g. "2019-09").

    Only inputs up to the month before are used. A month or province without the
    required inputs gets a null score, and ``input_coverage`` says why.
    """
    data = pd.read_parquet(DATASET) if data is None else data
    model = joblib.load(MODEL)["model"] if model is None else model
    month = pd.Timestamp(target_month).to_period("M").to_timestamp()

    rows = data[data["month"] == month]
    in_table = not rows.empty
    if not in_table:
        rows = data[["province_code", "province_name"]].drop_duplicates()
    rows = rows.sort_values("province_code", ignore_index=True)

    output = rows[["province_code", "province_name"]].copy()
    output["forecast_issued_at"] = (month - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    output["target_month"] = month.strftime("%Y-%m")
    output["reported_flood_score"] = np.nan
    output["top_factors"] = ""
    output["observed_reported_flood"] = rows["reported_flood"] if in_table else pd.NA
    output["observed_reported_flood"] = output["observed_reported_flood"].astype("Int8")

    if not in_table:
        output["input_coverage"] = _unavailable("month is outside the dataset")
        return output[COLUMNS]

    coverage = coverage_summary(rows)
    output["input_coverage"] = [_coverage(row) for _, row in coverage.iterrows()]
    history = rows["has_full_history"].astype(bool)
    covered = coverage["status"] != "insufficient"
    # Never let the imputer fill a gap silently at inference time.
    features = getattr(model, "features", None)
    complete = rows[list(features)].notna().all(axis=1) if features else pd.Series(True, index=rows.index)
    output.loc[covered & ~complete, "input_coverage"] = _unavailable("a model input is missing")
    output.loc[~history, "input_coverage"] = _unavailable("incomplete lag history")
    ready = history & covered & complete
    if ready.any():
        usable = rows[ready]
        output.loc[ready, "reported_flood_score"] = model.predict_proba(usable).to_numpy()
        contributions = model.contributions(usable)
        output.loc[ready, "top_factors"] = [format_factors(c) for _, c in contributions.iterrows()]
    return output[COLUMNS]
