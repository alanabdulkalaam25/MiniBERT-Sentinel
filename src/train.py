"""Fine-tune DistilBERT on the SMS spam task (CPU, weighted loss).

This is fine-tuning a pretrained checkpoint, not training a language model from
scratch. The pretrained weights come from ``distilbert-base-uncased``.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src import config
from src.data import load_split, to_dataset, truncation_stats


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    set_seed(seed)


def class_weights(labels) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2).astype(float)
    weights = counts.sum() / (2.0 * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weight: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weight.to(logits.device) if self.class_weight is not None else None
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float((preds == labels).mean()),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def build_training_arguments(output_dir: Path, num_training_steps: int) -> TrainingArguments:
    kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        fp16=config.FP16,
        seed=config.SEED,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=50,
        report_to="none",
        save_total_limit=2,
        dataloader_num_workers=0,
        use_cpu=True,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    # transformers >= 5 removed warmup_ratio; convert the configured ratio to
    # an explicit step count so the recipe stays identical.
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = config.WARMUP_RATIO
    else:
        kwargs["warmup_steps"] = max(1, round(config.WARMUP_RATIO * num_training_steps))
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:  # transformers < 4.41
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def main() -> dict:
    config.ensure_dirs()
    seed_everything()

    train_df = load_split("train")
    val_df = load_split("validation")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=2,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    train_ds = to_dataset(train_df, tokenizer)
    val_ds = to_dataset(val_df, tokenizer)

    weights = class_weights(train_df["label_id"])
    print(f"Class weights (ham, spam): {weights.tolist()}")

    checkpoint_dir = config.MODELS_DIR / "checkpoints"
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)

    steps_per_epoch = math.ceil(len(train_df) / config.TRAIN_BATCH_SIZE)
    num_training_steps = steps_per_epoch * config.NUM_TRAIN_EPOCHS
    print(f"Training steps: {num_training_steps} ({steps_per_epoch}/epoch)")

    trainer = WeightedTrainer(
        model=model,
        args=build_training_arguments(checkpoint_dir, num_training_steps),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        class_weight=weights,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    train_started = time.perf_counter()
    trainer.train()
    training_seconds = time.perf_counter() - train_started
    best_val = trainer.evaluate()
    print(f"Best validation metrics: {json.dumps(best_val, indent=2)}")

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.MODEL_DIR))
    tokenizer.save_pretrained(str(config.MODEL_DIR))

    full_df = load_split("train")
    stats = truncation_stats(full_df, tokenizer, config.MAX_LENGTH)
    stats["evaluated_on"] = "train split"
    (config.REPORTS_DIR / "truncation_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    log_history = trainer.state.log_history
    config.TRAIN_LOG_PATH.write_text(json.dumps(log_history, indent=2), encoding="utf-8")

    metadata = {
        "base_model": config.MODEL_NAME,
        "fine_tuned": True,
        "num_labels": 2,
        "class_weights": {"ham": float(weights[0]), "spam": float(weights[1])},
        "best_val_metrics": {k: v for k, v in best_val.items() if isinstance(v, (int, float))},
        "truncation": stats,
        "epochs": config.NUM_TRAIN_EPOCHS,
        "early_stopping_patience": 2,
        "training_time_seconds": round(training_seconds, 2),
    }
    (config.MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved fine-tuned model to {config.MODEL_DIR}")
    print(f"Truncation: {stats['pct_truncated']}% of training samples exceed {config.MAX_LENGTH} tokens")
    return metadata


if __name__ == "__main__":
    main()
