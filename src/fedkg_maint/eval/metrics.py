"""Prediction metrics required by brief step 7."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """PHM08 scoring function (Saxena et al., 2008). Asymmetric: predicting
    failure too late (d > 0) is penalised more than too early. Lower is better."""
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def rul_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
        "n": len(y_true),
    }


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising F1 on a validation set (0.5 if it has no positives)."""
    if y_true.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float | np.ndarray
) -> dict[str, float]:
    """Metrics for the multi-label "component k fails within the horizon" task.

    The headline task is *any* failure within the horizon, scored by the
    maximum component probability; per-component PR-AUC is macro-averaged.
    ``threshold`` may be per sample (pooling factories that tuned their own).
    """
    y_any = y_true.max(axis=1)
    score_any = probabilities.max(axis=1)
    has_both = 0 < y_any.sum() < len(y_any)
    per_component = [
        average_precision_score(y_true[:, k], probabilities[:, k])
        for k in range(y_true.shape[1])
        if y_true[:, k].sum() > 0
    ]
    return {
        "pr_auc": float(average_precision_score(y_any, score_any)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_any, score_any)) if has_both else float("nan"),
        "f1": float(f1_score(y_any, score_any >= threshold, zero_division=0)),
        "macro_component_pr_auc": float(np.mean(per_component)) if per_component else float("nan"),
        "positive_rate": float(y_any.mean()),
        "threshold": float(np.mean(threshold)),
        "n": len(y_true),
    }
