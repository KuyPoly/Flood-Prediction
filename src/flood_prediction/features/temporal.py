"""Lag, rolling and seasonal features on a complete province-month grid.

Every function uses only months before the target month M. Rows must hold one
entry per province and month with no gaps, so a shift of k rows is k months.
"""

import numpy as np
import pandas as pd

GROUP = "province_code"


def _check_grid(df: pd.DataFrame) -> None:
    ordered = df.sort_values([GROUP, "month"])
    step = ordered["month"].dt.year * 12 + ordered["month"].dt.month
    gaps = step.groupby(ordered[GROUP]).diff().dropna()
    if (gaps != 1).any():
        raise ValueError("Each province needs one row per consecutive month.")


def add_lags(df: pd.DataFrame, cols: list[str], lags=(1, 2, 3)) -> pd.DataFrame:
    """Add ``<col>_lag<k>``: the value of ``col`` k months before the row's month."""
    _check_grid(df)
    df = df.sort_values([GROUP, "month"], ignore_index=True)
    grouped = df.groupby(GROUP)
    new = {f"{col}_lag{k}": grouped[col].shift(k) for col in cols for k in lags}
    return df.assign(**new)


def add_rolling(df: pd.DataFrame, cols: list[str], window: int = 3, how: str = "mean") -> pd.DataFrame:
    """Add ``<col>_roll<window>_<how>`` over months M-window to M-1.

    The result is null unless all months in the window have a value.
    """
    _check_grid(df)
    df = df.sort_values([GROUP, "month"], ignore_index=True)
    new = {}
    for col in cols:
        previous = df.groupby(GROUP)[col].shift(1)
        rolled = previous.groupby(df[GROUP]).rolling(window, min_periods=window).agg(how)
        new[f"{col}_roll{window}_{how}"] = rolled.reset_index(level=0, drop=True)
    return df.assign(**new)


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    """Add the month of year as a point on a circle (``month_sin``, ``month_cos``)."""
    angle = 2 * np.pi * df["month"].dt.month / 12
    return df.assign(month_sin=np.sin(angle), month_cos=np.cos(angle))
