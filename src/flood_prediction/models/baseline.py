"""Seasonal baseline: how often each province reported a flood in that month."""

import pandas as pd


class SeasonalBaseline:
    """P(flood | province, month of year) with Laplace smoothing."""

    def fit(self, train_df: pd.DataFrame) -> "SeasonalBaseline":
        labelled = train_df.dropna(subset=["reported_flood"])
        keys = [labelled["province_code"], labelled["month"].dt.month]
        grouped = labelled["reported_flood"].astype(float).groupby(keys)
        self.rates_ = (grouped.sum() + 1) / (grouped.count() + 2)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        keys = pd.MultiIndex.from_arrays([df["province_code"], df["month"].dt.month])
        return pd.Series(self.rates_.reindex(keys).to_numpy(), index=df.index)
