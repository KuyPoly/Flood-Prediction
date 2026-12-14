"""Logistic regression on the lagged features, with optional Platt scaling."""

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.features.build import FEATURE_COLUMNS

# scikit-learn 1.10 prefers ``alpha``, but older versions only accept ``C``.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


class LogisticModel:
    """Fitted on rows with a label and a full lag history.

    ``predict_proba`` returns the class-balanced score, or the calibrated one
    once ``calibrate`` has been called.
    """

    def __init__(self, C: float = 1.0, features: list[str] = FEATURE_COLUMNS):
        self.C = C
        self.features = list(features)
        self.calibrator = None

    def fit(self, train_df: pd.DataFrame) -> "LogisticModel":
        rows = train_df[train_df["has_full_history"]].dropna(subset=["reported_flood"])
        self.pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)),
            ]
        ).fit(rows[self.features], rows["reported_flood"].astype(int))
        return self

    def calibrate(self, y_true: np.ndarray, raw_score: np.ndarray) -> "LogisticModel":
        """Fit Platt scaling. Use out-of-fold validation predictions only."""
        self.calibrator = LogisticRegression(C=1e6).fit(_logit(raw_score), y_true.astype(int))
        return self

    def apply_calibration(self, raw_score: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return np.asarray(raw_score)
        return self.calibrator.predict_proba(_logit(raw_score))[:, 1]

    def raw_score(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[self.features])[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.apply_calibration(self.raw_score(df)), index=df.index)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coefficient x standardised value: each feature's push on the log-odds."""
        scaled = self.pipeline[:-1].transform(df[self.features])
        values = scaled * self.pipeline["model"].coef_[0]
        return pd.DataFrame(values, index=df.index, columns=self.features)


def _logit(score: np.ndarray) -> np.ndarray:
    score = np.clip(np.asarray(score, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(score / (1 - score)).reshape(-1, 1)
