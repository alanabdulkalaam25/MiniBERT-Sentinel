"""Data loading, deduplication, splitting, and tokenization.

The UCI SMS Spam Collection contains near-duplicate messages. We normalise for
comparison (lowercase + collapsed whitespace), drop duplicates *before* any
split, and only then create a stratified 80/10/10 split. Splitting first would
leak near-identical messages across train/test and inflate the scores.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def normalize_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace for duplicate detection only.

    The original text is preserved for training; this normalised key is never
    fed to the model.
    """
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or config.RAW_CORPUS
    if not path.exists():
        raise FileNotFoundError(
            f"Raw corpus not found at {path}. Download the UCI SMS Spam "
            "Collection zip and extract SMSSpamCollection into data/raw/uci/."
        )
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1",
    )
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(config.LABEL2ID)].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].copy()
    df["label_id"] = df["label"].map(config.LABEL2ID).astype(int)
    return df.reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    before = len(df)
    df = df.copy()
    df["dedup_key"] = df["text"].map(normalize_for_dedup)

    conflicts = int(
        df.groupby("dedup_key")["label_id"].nunique().gt(1).sum()
    )
    duplicates = int(df.duplicated(subset="dedup_key").sum())

    deduped = df.drop_duplicates(subset="dedup_key", keep="first").reset_index(drop=True)
    stats = {
        "rows_before_dedupe": before,
        "rows_after_dedupe": len(deduped),
        "duplicates_removed": duplicates,
        "duplicate_rate": round(duplicates / before, 6) if before else 0.0,
        "duplicate_keys_with_conflicting_labels": conflicts,
    }
    return deduped.drop(columns=["dedup_key"]), stats


def split_dataset(
    df: pd.DataFrame, cfg: config.SplitConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = cfg or config.SplitConfig()
    train_df, temp_df = train_test_split(
        df,
        test_size=cfg.val_fraction + cfg.test_fraction,
        stratify=df["label_id"],
        random_state=cfg.seed,
    )
    relative_test = cfg.test_fraction / (cfg.val_fraction + cfg.test_fraction)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["label_id"],
        random_state=cfg.seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _split_summary(name: str, frame: pd.DataFrame) -> dict[str, Any]:
    spam = int((frame["label_id"] == 1).sum())
    return {
        "rows": len(frame),
        "ham": len(frame) - spam,
        "spam": spam,
        "spam_ratio": round(spam / len(frame), 6) if len(frame) else 0.0,
    }


def token_lengths(texts: list[str], tokenizer, max_length: int) -> list[int]:
    """Token counts without padding or truncation (for truncation reporting)."""
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_length=True,
    )
    return list(encoded["length"])


def truncation_stats(
    df: pd.DataFrame, tokenizer, max_length: int = config.MAX_LENGTH
) -> dict[str, Any]:
    lengths = token_lengths(df["text"].tolist(), tokenizer, max_length)
    series = pd.Series(lengths)
    truncated = int((series > max_length).sum())
    return {
        "max_length": max_length,
        "samples": len(series),
        "samples_truncated": truncated,
        "pct_truncated": round(100 * truncated / len(series), 4) if len(series) else 0.0,
        "token_length_mean": round(float(series.mean()), 2),
        "token_length_median": int(series.median()),
        "token_length_p95": int(series.quantile(0.95)),
        "token_length_p99": int(series.quantile(0.99)),
        "token_length_max": int(series.max()),
    }


def to_dataset(df: pd.DataFrame, tokenizer, max_length: int = config.MAX_LENGTH):
    """Tokenize a split into a Hugging Face Dataset."""
    from datasets import Dataset

    enc = tokenizer(
        df["text"].tolist(),
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    enc["labels"] = df["label_id"].tolist()
    return Dataset.from_dict(enc)


def prepare_data(force: bool = False) -> dict[str, Any]:
    """Load, dedupe, split, and persist the three CSVs plus split stats."""
    config.ensure_dirs()
    if not force and all(
        p.exists()
        for p in (
            config.TRAIN_CSV,
            config.VAL_CSV,
            config.TEST_CSV,
            config.SPLIT_STATS,
        )
    ):
        return json.loads(config.SPLIT_STATS.read_text(encoding="utf-8"))

    df = load_raw()
    raw_counts = {
        "rows_raw": len(df),
        "ham_raw": int((df["label_id"] == 0).sum()),
        "spam_raw": int((df["label_id"] == 1).sum()),
        "spam_ratio_raw": round(float(df["label_id"].mean()), 6),
    }
    deduped, dedupe_stats = deduplicate(df)
    train_df, val_df, test_df = split_dataset(deduped)

    train_df.to_csv(config.TRAIN_CSV, index=False)
    val_df.to_csv(config.VAL_CSV, index=False)
    test_df.to_csv(config.TEST_CSV, index=False)

    stats = {
        **raw_counts,
        **dedupe_stats,
        "splits": {
            "train": _split_summary("train", train_df),
            "validation": _split_summary("validation", val_df),
            "test": _split_summary("test", test_df),
        },
        "seed": config.SEED,
        "split_fractions": {
            "train": config.SPLIT_FRACTIONS[0],
            "validation": config.SPLIT_FRACTIONS[1],
            "test": config.SPLIT_FRACTIONS[2],
        },
    }
    config.SPLIT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_split(name: str) -> pd.DataFrame:
    paths = {
        "train": config.TRAIN_CSV,
        "validation": config.VAL_CSV,
        "test": config.TEST_CSV,
    }
    path = paths[name]
    if not path.exists():
        prepare_data()
    return pd.read_csv(path)


def plot_length_histogram(path: Path | None = None) -> Path:
    """EDA: message character-length distribution by class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_split("train")
    path = path or (config.REPORTS_DIR / "eda_length_histogram.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = range(0, 400, 20)
    ax.hist(df.loc[df.label_id == 0, "text"].str.len(), bins=bins, alpha=0.65, label="ham")
    ax.hist(df.loc[df.label_id == 1, "text"].str.len(), bins=bins, alpha=0.65, label="spam")
    ax.set_xlabel("Message length (characters)")
    ax.set_ylabel("Number of messages")
    ax.set_title("Training split: message length by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    stats = prepare_data(force=True)
    print(json.dumps(stats, indent=2))
    print(f"EDA plot written to {plot_length_histogram()}")
