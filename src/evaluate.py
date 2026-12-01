"""Evaluate the fine-tuned model on the held-out test set exactly once.

Threshold selection happens on validation. The test split is loaded, scored,
and written to reports/ a single time per evaluation run.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import load_split, truncation_stats
from src.metrics_utils import binary_metrics, threshold_sweep


def load_model(model_dir: Path | None = None):
    model_dir = model_dir or config.MODEL_DIR
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    return tokenizer, model


def predict_proba(texts: list[str], tokenizer, model, batch_size: int = 32) -> np.ndarray:
    probs: list[float] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=config.MAX_LENGTH,
                padding=True,
            )
            logits = model(**encoded).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return np.asarray(probs)


def plot_confusion(matrix: dict, threshold: float, path: Path) -> None:
    cm = np.array([[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    disp = ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"])
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Test confusion matrix (threshold={threshold})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curve(y_true, y_prob, path: Path) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, label=f"DistilBERT (PR-AUC = {ap:.4f})")
    ax.axhline(y=float(np.mean(y_true)), color="grey", linestyle="--", label="Prevalence")
    ax.set_xlabel("Recall (spam)")
    ax.set_ylabel("Precision (spam)")
    ax.set_title("Precision-recall curve, test set")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return float(ap)


def plot_training_curves(path: Path) -> dict:
    if not config.TRAIN_LOG_PATH.exists():
        return {}
    history = json.loads(config.TRAIN_LOG_PATH.read_text(encoding="utf-8"))
    train_loss = [(h["step"], h["loss"]) for h in history if "loss" in h and "step" in h]
    # The final trainer.evaluate() after training logs a duplicate eval at the
    # last epoch; keep the first evaluation per epoch so the curve has one
    # point per real epoch.
    evals = []
    seen_epochs: set[float] = set()
    for entry in history:
        if "eval_f1" not in entry:
            continue
        epoch = round(float(entry.get("epoch", 0.0)), 3)
        if epoch in seen_epochs:
            continue
        seen_epochs.add(epoch)
        evals.append(entry)
    evals.sort(key=lambda h: float(h.get("epoch", 0.0)))
    if not train_loss and not evals:
        return {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if train_loss:
        axes[0].plot([s for s, _ in train_loss], [l for _, l in train_loss], marker="o", ms=3)
        axes[0].set_xlabel("Training step")
        axes[0].set_ylabel("Weighted cross-entropy loss")
        axes[0].set_title("Training loss")
    else:
        axes[0].axis("off")

    if evals:
        epochs = list(range(1, len(evals) + 1))
        axes[1].plot(epochs, [h["eval_f1"] for h in evals], marker="o", label="Validation F1")
        if any("eval_loss" in h for h in evals):
            ax2 = axes[1].twinx()
            ax2.plot(epochs, [h.get("eval_loss", np.nan) for h in evals], marker="s", color="tab:red", label="Validation loss")
            ax2.set_ylabel("Validation loss", color="tab:red")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation F1 (spam)")
        axes[1].set_title("Validation F1 / loss per epoch")
        axes[1].set_xticks(epochs)
        axes[1].legend(loc="lower left")
    else:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {
        "epochs_logged": len(evals),
        "eval_f1": [round(h["eval_f1"], 6) for h in evals],
        "eval_loss": [round(h["eval_loss"], 6) for h in evals if "eval_loss" in h],
    }


def redact(text: str) -> str:
    """Mask digit runs in error-analysis examples (phone/OTP-like content)."""
    import re

    text = re.sub(r"\b\d{3,}\b", "[NUM]", text)
    text = re.sub(r"[^\s@]+@[^\s@]+\.[^\s@]+", "[EMAIL]", text)
    return text


def write_error_analysis(test_df, probs, threshold: float, path: Path) -> list[dict]:
    preds = (probs >= threshold).astype(int)
    wrong = test_df.assign(prob=probs, pred=preds)
    wrong = wrong[wrong["label_id"] != wrong["pred"]].copy()
    wrong["margin"] = (wrong["prob"] - threshold).abs()
    # Show the most confident mistakes first: they reveal systematic failure modes.
    wrong = wrong.sort_values("margin", ascending=False).head(10)

    rows = []
    lines = [
        "# Error analysis — misclassified test messages",
        "",
        f"Threshold: {threshold}. Sorted by distance from the decision boundary "
        "(most confident errors first). Numbers and emails are masked; the source "
        "corpus is a public research dataset. Showing up to 10; if the model made "
        "fewer than 10 errors, every error is listed.",
        "",
        "| # | True | Predicted | P(spam) | Length (chars) | Message |",
        "|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(wrong.itertuples(), start=1):
        text = redact(str(row.text)).replace("|", "\\|")
        rows.append(
            {
                "text": str(row.text),
                "true": config.ID2LABEL[int(row.label_id)],
                "predicted": config.ID2LABEL[int(row.pred)],
                "spam_probability": round(float(row.prob), 6),
                "length_chars": len(str(row.text)),
            }
        )
        lines.append(
            f"| {i} | {config.ID2LABEL[int(row.label_id)]} | "
            f"{config.ID2LABEL[int(row.pred)]} | {row.prob:.4f} | "
            f"{len(str(row.text))} | {text} |"
        )

    false_positives = int(((preds == 1) & (test_df["label_id"] == 0)).sum())
    false_negatives = int(((preds == 0) & (test_df["label_id"] == 1)).sum())
    lines += [
        "",
        f"Total test errors: {false_positives + false_negatives} "
        f"({false_positives} false positives, {false_negatives} false negatives) "
        f"out of {len(test_df)} messages.",
        "",
        "## Observed patterns",
        "",
        "_Filled in after inspecting this run's actual errors (see below)._",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return rows


def main() -> dict:
    config.ensure_dirs()
    started = time.perf_counter()

    tokenizer, model = load_model()
    val_df = load_split("validation")
    test_df = load_split("test")

    # Truncation is a property of the whole corpus + tokenizer, not just test.
    all_df = pd.concat([load_split("train"), val_df, test_df], ignore_index=True)
    truncation = truncation_stats(all_df, tokenizer, config.MAX_LENGTH)
    truncation["evaluated_on"] = "all splits (train + validation + test)"
    (config.REPORTS_DIR / "truncation_stats.json").write_text(
        json.dumps(truncation, indent=2), encoding="utf-8"
    )

    # ---- Threshold tuning: validation only ----
    val_probs = predict_proba(val_df["text"].tolist(), tokenizer, model)
    sweep = threshold_sweep(
        val_df["label_id"], val_probs, max_fpr=config.MAX_ACCEPTABLE_FPR
    )
    threshold = sweep["chosen_threshold"]
    config.THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "chosen_threshold": threshold,
                "chosen_on": "validation",
                "max_acceptable_fpr": config.MAX_ACCEPTABLE_FPR,
                "constraint_satisfied": sweep["constraint_satisfied"],
                "selection_rule": sweep["selection_rule"],
                "validation_metrics_at_threshold": sweep["validation_metrics_at_threshold"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---- Single evaluation of the test set ----
    test_probs = predict_proba(test_df["text"].tolist(), tokenizer, model)
    test_metrics = binary_metrics(test_df["label_id"], test_probs, threshold)
    report_text = classification_report(
        test_df["label_id"],
        (test_probs >= threshold).astype(int),
        target_names=["ham", "spam"],
        digits=4,
        zero_division=0,
    )

    plot_confusion(
        test_metrics["confusion_matrix"],
        test_metrics["threshold"],
        config.REPORTS_DIR / "confusion_matrix.png",
    )
    pr_auc = plot_pr_curve(
        test_df["label_id"], test_probs, config.REPORTS_DIR / "pr_curve.png"
    )
    curve_info = plot_training_curves(config.REPORTS_DIR / "training_curves.png")
    errors = write_error_analysis(
        test_df, test_probs, threshold, config.ERROR_ANALYSIS_PATH
    )

    baseline = {}
    if config.BASELINE_METRICS_PATH.exists():
        baseline = json.loads(config.BASELINE_METRICS_PATH.read_text(encoding="utf-8"))

    truncation = {}
    if (config.REPORTS_DIR / "truncation_stats.json").exists():
        truncation = json.loads(
            (config.REPORTS_DIR / "truncation_stats.json").read_text(encoding="utf-8")
        )

    split_stats = {}
    if config.SPLIT_STATS.exists():
        split_stats = json.loads(config.SPLIT_STATS.read_text(encoding="utf-8"))

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": config.MODEL_NAME,
            "version": config.MODEL_VERSION,
            "fine_tuned": True,
            "num_labels": 2,
            "max_length": config.MAX_LENGTH,
            "threshold": threshold,
        },
        "distilbert": {
            "validation": sweep["validation_metrics_at_threshold"],
            "test": test_metrics,
            "threshold_selection": {
                "chosen_threshold": threshold,
                "max_acceptable_fpr": config.MAX_ACCEPTABLE_FPR,
                "constraint_satisfied": sweep["constraint_satisfied"],
                "selection_rule": sweep["selection_rule"],
                "sweep": sweep["sweep"],
            },
            "classification_report": report_text,
            "pr_auc_check": round(pr_auc, 6),
            "training_curves": curve_info,
            "error_analysis": errors,
        },
        "baseline": {
            "model": baseline.get("model"),
            "validation": baseline.get("validation"),
            "test": baseline.get("test"),
            "threshold": baseline.get("threshold_selection", {}).get("chosen_threshold"),
        },
        "majority_class": {
            "test_accuracy": baseline.get("majority_class_baseline_test_accuracy"),
        },
        "truncation": truncation,
        "data": split_stats,
        "test_set": {
            "rows": len(test_df),
            "scored_runs": 1,
            "evaluated_once_for_model_selection": True,
            "note": "Threshold selected on validation; no test-based tuning.",
        },
        "evaluation_runtime_seconds": round(time.perf_counter() - started, 2),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Keep the chosen threshold next to the weights so a Hub push carries it.
    if config.MODEL_DIR.exists():
        (config.MODEL_DIR / "threshold.json").write_text(
            json.dumps({"chosen_threshold": threshold, "chosen_on": "validation"}, indent=2),
            encoding="utf-8",
        )

    print(json.dumps({k: test_metrics[k] for k in (
        "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "false_positive_rate", "false_negative_rate"
    )}, indent=2))
    print(report_text)
    print(f"Wrote {config.METRICS_PATH}, confusion_matrix.png, pr_curve.png, training_curves.png")
    print(f"Wrote {config.ERROR_ANALYSIS_PATH}")
    return metrics


if __name__ == "__main__":
    main()
