"""Chronological backtests: fit on the past, predict a later window."""

import pandas as pd


def run_backtest(model, df: pd.DataFrame, window, fit: bool = True) -> pd.DataFrame:
    """Predict the labelled months in ``window`` = (start, end), inclusive.

    With ``fit`` the model is first fitted on all months before the window, so it
    never sees the months it is scored on. Returns ``province_code``, ``month``,
    ``y_true`` and ``y_score``.
    """
    start, end = (pd.Timestamp(value) for value in window)
    if fit:
        model.fit(df[df["month"] < start])
    rows = df[df["month"].between(start, end)].dropna(subset=["reported_flood"])
    return pd.DataFrame(
        {
            "province_code": rows["province_code"],
            "month": rows["month"],
            "y_true": rows["reported_flood"].astype(int),
            "y_score": model.predict_proba(rows),
        }
    ).reset_index(drop=True)
