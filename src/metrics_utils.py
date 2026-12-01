"""Shared metric and threshold utilities (spam = positive class)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true, y_prob, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 6),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "labels": [["ham", "spam"], ["ham", "spam"]],
            "layout": "rows=true [ham, spam], cols=pred [ham, spam]",
        },
        "support": {
            "ham": int((y_true == 0).sum()),
            "spam": int((y_true == 1).sum()),
            "total": int(len(y_true)),
        },
    }


def threshold_sweep(
    y_true,
    y_prob,
    max_fpr: float = 0.02,
    low: float = 0.1,
    high: float = 0.9,
    step: float = 0.01,
) -> dict[str, Any]:
    """Sweep thresholds; pick max F1 subject to FPR <= max_fpr.

    If no threshold satisfies the FPR constraint, fall back to the threshold
    with the best F1 and say so explicitly in the result.
    """
    rows = []
    for t in np.round(np.arange(low, high + step / 2, step), 4):
        m = binary_metrics(y_true, y_prob, float(t))
        rows.append(
            {
                "threshold": float(t),
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "false_positive_rate": m["false_positive_rate"],
            }
        )

    feasible = [r for r in rows if r["false_positive_rate"] <= max_fpr]
    constrained = bool(feasible)
    pool = feasible if feasible else rows
    best = max(pool, key=lambda r: (r["f1"], -r["false_positive_rate"]))
    return {
        "chosen_threshold": round(float(best["threshold"]), 4),
        "chosen_on": "validation",
        "max_acceptable_fpr": max_fpr,
        "constraint_satisfied": constrained,
        "selection_rule": (
            "max F1 subject to FPR <= max_acceptable_fpr"
            if constrained
            else "no threshold met the FPR constraint; fell back to max F1"
        ),
        "validation_metrics_at_threshold": binary_metrics(y_true, y_prob, best["threshold"]),
        "sweep": rows,
    }
