"""Tune, fit and save the logistic regression, and record the baseline to beat.

Everything here uses the training years only; the test years are never read.
"""

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from flood_prediction.config import OUTPUTS, load_split
from flood_prediction.evaluation.backtest import run_backtest
from flood_prediction.evaluation.metrics import best_f1_threshold, score
from flood_prediction.features.build import DATASET, FEATURE_COLUMNS
from flood_prediction.models.baseline import SeasonalBaseline
from flood_prediction.models.logistic import LogisticModel

C_GRID = (0.01, 0.1, 1.0, 10.0)
MODELS = OUTPUTS / "models"


class TreeModel:
    """HistGradientBoosting, compared with logistic regression."""

    def fit(self, train_df):
        rows = train_df[train_df["has_full_history"]].dropna(subset=["reported_flood"])
        self.model = HistGradientBoostingClassifier(
            class_weight="balanced", learning_rate=0.05, max_depth=3, random_state=0
        ).fit(rows[FEATURE_COLUMNS], rows["reported_flood"].astype(int))
        return self

    def predict_proba(self, df):
        return pd.Series(self.model.predict_proba(df[FEATURE_COLUMNS])[:, 1], index=df.index)


def cross_validate(model, df, folds):
    """Return pooled out-of-fold predictions and the PR-AUC of each fold."""
    results = [run_backtest(model, df, fold) for fold in folds]
    aucs = [float(average_precision_score(r["y_true"], r["y_score"])) for r in results]
    return pd.concat(results, ignore_index=True), aucs


def summarise(oof, aucs):
    threshold = best_f1_threshold(oof["y_true"], oof["y_score"])
    return {
        "mean_pr_auc": float(np.mean(aucs)),
        "fold_pr_auc": aucs,
        "threshold": threshold,
        "pooled": score(oof["y_true"], oof["y_score"], threshold),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    split = load_split()
    folds = split["validation_folds"]
    df = pd.read_parquet(DATASET)
    df = df[df["split"] == "train"].reset_index(drop=True)

    baseline = summarise(*cross_validate(SeasonalBaseline(), df, folds))
    logging.info("Baseline: mean fold PR-AUC %.3f", baseline["mean_pr_auc"])

    search = {}
    for C in C_GRID:
        search[C] = cross_validate(LogisticModel(C), df, folds)
        logging.info("Logistic C=%-5g mean fold PR-AUC %.3f", C, np.mean(search[C][1]))
    best_c = max(C_GRID, key=lambda C: np.mean(search[C][1]))
    oof, aucs = search[best_c]
    logistic = summarise(oof, aucs)

    tree = summarise(*cross_validate(TreeModel(), df, folds))
    logging.info("Tree model: mean fold PR-AUC %.3f", tree["mean_pr_auc"])

    # Class balancing inflates the scores, so map them to report frequencies.
    model = LogisticModel(best_c).fit(df)
    model.calibrate(oof["y_true"].to_numpy(), oof["y_score"].to_numpy())
    threshold = float(model.apply_calibration(np.array([logistic["threshold"]]))[0])

    MODELS.mkdir(parents=True, exist_ok=True)
    baseline_model = SeasonalBaseline().fit(df)
    joblib.dump({"model": model, "baseline": baseline_model}, MODELS / "model.joblib")
    metadata = {
        "model": "logistic_regression",
        "C": best_c,
        "threshold": threshold,
        "baseline_threshold": baseline["threshold"],
        "calibration": "Platt scaling fitted on out-of-fold validation predictions",
        "features": FEATURE_COLUMNS,
        "train_range": split["train"],
        "validation_folds": folds,
        "unreliable_label_years": split.get("unreliable_label_years", []),
        "selection": (
            "Logistic regression is kept for its additive, per-feature explanations; "
            "gradient boosting is recorded for comparison only."
        ),
        "c_search": {str(C): {"mean_pr_auc": float(np.mean(aucs)), "fold_pr_auc": aucs}
                     for C, (_, aucs) in search.items()},
        "validation": {
            "note": "Thresholds and raw-score metrics come from pooled fold predictions.",
            "baseline": baseline,
            "logistic": logistic,
            "hist_gradient_boosting": tree,
        },
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logging.info("Saved model (C=%g, threshold %.3f) to %s.", best_c, threshold, MODELS)


if __name__ == "__main__":
    main()
