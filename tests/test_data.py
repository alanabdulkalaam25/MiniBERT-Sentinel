"""Data integrity tests: dedupe before split, stratified sizes, no leakage."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data import deduplicate, normalize_for_dedup, split_dataset

pytestmark = pytest.mark.skipif(
    not config.TRAIN_CSV.exists(),
    reason="Processed splits not present; run `python -m src.data` first.",
)


@pytest.fixture(scope="module")
def splits():
    return (
        pd.read_csv(config.TRAIN_CSV),
        pd.read_csv(config.VAL_CSV),
        pd.read_csv(config.TEST_CSV),
    )


def test_dedupe_removes_normalized_duplicates():
    df = pd.DataFrame(
        {
            "text": ["Hello  World", "hello world", "Unique message"],
            "label": ["ham", "ham", "spam"],
            "label_id": [0, 0, 1],
        }
    )
    deduped, stats = deduplicate(df)
    assert len(deduped) == 2
    assert stats["duplicates_removed"] == 1
    assert normalize_for_dedup("  Hello   World ") == "hello world"


def test_split_sizes(splits):
    train, val, test = splits
    total = len(train) + len(val) + len(test)
    assert abs(len(train) / total - 0.8) < 0.01
    assert abs(len(val) / total - 0.1) < 0.01
    assert abs(len(test) / total - 0.1) < 0.01


def test_split_stratification(splits):
    train, val, test = splits
    overall = pd.concat([train, val, test])["label_id"].mean()
    for frame in (train, val, test):
        assert abs(frame["label_id"].mean() - overall) < 0.01


def test_no_normalized_text_leakage(splits):
    train, val, test = splits
    train_keys = set(train["text"].map(normalize_for_dedup))
    for frame in (val, test):
        keys = set(frame["text"].map(normalize_for_dedup))
        assert train_keys.isdisjoint(keys)
    assert set(val["text"].map(normalize_for_dedup)).isdisjoint(
        set(test["text"].map(normalize_for_dedup))
    )


def test_split_dataset_is_deterministic():
    df = pd.DataFrame(
        {
            "text": [f"message {i}" for i in range(100)],
            "label": ["ham"] * 87 + ["spam"] * 13,
            "label_id": [0] * 87 + [1] * 13,
        }
    )
    a = split_dataset(df)
    b = split_dataset(df)
    for left, right in zip(a, b):
        assert left["text"].tolist() == right["text"].tolist()
