"""TF-IDF + Logistic Regression baseline on the identical splits.

The baseline is intentionally strong: TF-IDF with word bigrams is hard to beat
on short SMS. Reporting it honestly is part of the point.
"""

from __future__ import annotations

import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config
from src.data import load_split
from src.metrics_utils import binary_metrics, threshold_sweep


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=config.SEED,
                ),
            ),
        ]
    )


def main() -> dict:
    config.ensure_dirs()
    train_df = load_split("train")
    val_df = load_split("validation")
    test_df = load_split("test")

    pipe = build_pipeline()
    pipe.fit(train_df["text"], train_df["label_id"])

    val_prob = pipe.predict_proba(val_df["text"])[:, 1]
    sweep = threshold_sweep(
        val_df["label_id"],
        val_prob,
        max_fpr=config.MAX_ACCEPTABLE_FPR,
    )
    threshold = sweep["chosen_threshold"]

    test_prob = pipe.predict_proba(test_df["text"])[:, 1]
    test_metrics = binary_metrics(test_df["label_id"], test_prob, threshold)
    val_metrics = binary_metrics(val_df["label_id"], val_prob, threshold)

    majority_pred = [int(train_df["label_id"].mode()[0])] * len(test_df)
    majority_accuracy = float(
        (test_df["label_id"].to_numpy() == majority_pred).mean()
    )

    result = {
        "model": "tfidf-word-1-2 + logistic-regression (class_weight=balanced)",
        "threshold_selection": sweep,
        "validation": val_metrics,
        "test": test_metrics,
        "majority_class_baseline_test_accuracy": round(majority_accuracy, 6),
        "test_evaluated_once": True,
    }

    config.BASELINE_METRICS_PATH.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    joblib.dump(pipe, config.BASELINE_PATH)

    print(f"Chosen threshold (validation): {threshold}")
    print(f"Validation: {json.dumps({k: val_metrics[k] for k in ('accuracy','precision','recall','f1','roc_auc','pr_auc')})}")
    print(f"Test:       {json.dumps({k: test_metrics[k] for k in ('accuracy','precision','recall','f1','roc_auc','pr_auc')})}")
    print(f"Majority-class test accuracy: {majority_accuracy:.4f}")
    print(f"Saved model to {config.BASELINE_PATH}")
    print(f"Saved metrics to {config.BASELINE_METRICS_PATH}")
    return result


if __name__ == "__main__":
    main()
