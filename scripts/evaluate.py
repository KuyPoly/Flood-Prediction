"""Score the saved model and the seasonal baseline on the test years.

Nothing is fitted here. Writes metrics, predictions, plots and error tables to
outputs/evaluation/.
"""

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, brier_score_loss

from flood_prediction.config import OUTPUTS, load_split
from flood_prediction.evaluation.backtest import run_backtest
from flood_prediction.evaluation.metrics import score
from flood_prediction.features.build import DATASET

EVALUATION = OUTPUTS / "evaluation"
WET_MONTHS = range(5, 11)


def error_table(predictions: pd.DataFrame, by: str, threshold: float) -> pd.DataFrame:
    rows = []
    for key, group in predictions.groupby(by):
        predicted = group["y_score"] >= threshold
        result = score(group["y_true"], group["y_score"], threshold)
        result["false_positives"] = int((predicted & (group["y_true"] == 0)).sum())
        result["false_negatives"] = int((~predicted & (group["y_true"] == 1)).sum())
        rows.append({by: key, **result})
    return pd.DataFrame(rows)


def save_table(table: pd.DataFrame, by: str, name: str) -> None:
    table.to_csv(EVALUATION / f"{name}.csv", index=False)
    axis = table.plot.bar(
        x=by, y=["false_positives", "false_negatives"], figsize=(10, 4), ylabel="province-months"
    )
    axis.figure.tight_layout()
    axis.figure.savefig(EVALUATION / f"{name}.png", dpi=150)
    plt.close(axis.figure)


def save_figure(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(EVALUATION / name, dpi=150)
    plt.close(figure)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bundle = joblib.load(OUTPUTS / "models" / "model.joblib")
    metadata = json.loads((OUTPUTS / "models" / "metadata.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(DATASET)
    split = load_split()
    window = split["test"]
    EVALUATION.mkdir(parents=True, exist_ok=True)

    model = run_backtest(bundle["model"], df, window, fit=False)
    baseline = run_backtest(bundle["baseline"], df, window, fit=False)
    thresholds = {"baseline": metadata["baseline_threshold"], "model": metadata["threshold"]}
    # Months with a null label (unreliable years) are not scored, so name the
    # months that actually were.
    scored = [model["month"].min().strftime("%Y-%m"), model["month"].max().strftime("%Y-%m")]
    span = f"{scored[0][:4]}-{scored[1][:4]}"

    metrics = {
        "test_range": window,
        "scored_range": scored,
        "unreliable_label_years": split.get("unreliable_label_years", []),
        "thresholds": thresholds,
    }
    for name, result in (("baseline", baseline), ("model", model)):
        metrics[name] = score(result["y_true"], result["y_score"], thresholds[name])
        metrics[name]["brier"] = float(brier_score_loss(result["y_true"], result["y_score"]))
        metrics[name]["mean_score"] = float(result["y_score"].mean())
        metrics[name]["positive_rate"] = float(result["y_true"].mean())
    (EVALUATION / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions = model.rename(columns={"y_score": "model_score"})
    predictions["baseline_score"] = baseline["y_score"]
    predictions.to_csv(EVALUATION / "test_predictions.csv", index=False)

    figure, axis = plt.subplots(figsize=(6, 5))
    for name, result in (("Seasonal baseline", baseline), ("Logistic regression", model)):
        PrecisionRecallDisplay.from_predictions(result["y_true"], result["y_score"], name=name, ax=axis)
    axis.set_title(f"Test precision-recall, {span}")
    save_figure(figure, "pr_curve.png")

    figure, axis = plt.subplots(figsize=(6, 5))
    for name, result in (("Seasonal baseline", baseline), ("Logistic regression", model)):
        CalibrationDisplay.from_predictions(
            result["y_true"], result["y_score"], n_bins=8, strategy="quantile", name=name, ax=axis
        )
    axis.set_title(f"Test calibration, {span}")
    save_figure(figure, "calibration.png")

    figure, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        model["y_true"],
        model["y_score"] >= thresholds["model"],
        display_labels=["no report", "report"],
        ax=axis,
    )
    axis.set_title(f"Model at threshold {thresholds['model']:.2f}")
    save_figure(figure, "confusion_matrix.png")

    by_province = model.assign(province=model["province_code"])
    save_table(error_table(by_province, "province", thresholds["model"]), "province", "errors_by_province")
    seasons = model["month"].dt.month.isin(WET_MONTHS).map({True: "wet (May-Oct)", False: "dry (Nov-Apr)"})
    save_table(
        error_table(model.assign(season=seasons), "season", thresholds["model"]),
        "season",
        "errors_by_season",
    )

    for name in ("baseline", "model"):
        m = metrics[name]
        logging.info(
            "%-8s PR-AUC %.3f precision %.3f recall %.3f F1 %.3f Brier %.4f (n=%d, %d positive)",
            name, m["pr_auc"], m["precision"], m["recall"], m["f1"], m["brier"], m["n"], m["n_positive"],
        )


if __name__ == "__main__":
    main()
