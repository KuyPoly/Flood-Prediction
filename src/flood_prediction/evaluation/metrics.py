"""Scores for rare-event flood-report predictions."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def score(y_true, y_score, threshold: float) -> dict:
    """Return PR-AUC, precision, recall and F1, plus the counts behind them."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    predicted = y_score >= threshold
    tp = int((predicted & (y_true == 1)).sum())
    precision = tp / predicted.sum() if predicted.any() else 0.0
    recall = tp / y_true.sum() if y_true.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)) if y_true.any() else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def best_f1_threshold(y_true, y_score) -> float:
    precision, recall, thresholds = precision_recall_curve(np.asarray(y_true, dtype=int), y_score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])
