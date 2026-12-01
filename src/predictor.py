"""Load-once inference wrapper used by the API and the Gradio demo."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config


def _resolve_model_source() -> str:
    if (config.MODEL_DIR / "config.json").exists():
        return str(config.MODEL_DIR)
    return config.HF_REPO_ID


class SentinelPredictor:
    """Thread-safe, load-once classifier.

    The model is loaded in ``__init__`` (called once from the FastAPI lifespan)
    and reused for every request. Raw message text is never logged or stored.
    """

    def __init__(
        self,
        model_source: str | None = None,
        threshold: float | None = None,
        device: str = "cpu",
    ):
        self.model_source = model_source or _resolve_model_source()
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_source)
        self.model.to(self.device)
        self.model.eval()
        self.threshold = threshold if threshold is not None else self._load_threshold()
        self.version = config.MODEL_VERSION
        self._lock = threading.Lock()
        self._warmup()

    @staticmethod
    def _load_threshold() -> float:
        if config.THRESHOLD_PATH.exists():
            data = json.loads(config.THRESHOLD_PATH.read_text(encoding="utf-8"))
            return float(data.get("chosen_threshold", config.DEFAULT_THRESHOLD))
        if config.METRICS_PATH.exists():
            data = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
            return float(
                data.get("distilbert", {}).get("test", {}).get("threshold", config.DEFAULT_THRESHOLD)
            )
        return config.DEFAULT_THRESHOLD

    def _warmup(self) -> None:
        with torch.no_grad():
            batch = self.tokenizer(
                "warmup", return_tensors="pt", truncation=True, max_length=config.MAX_LENGTH
            ).to(self.device)
            self.model(**batch)

    def _probabilities(self, texts: list[str]) -> list[float]:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=True,
        ).to(self.device)
        with self._lock, torch.no_grad():
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
        return probs.cpu().tolist()

    def predict(self, text: str) -> dict[str, Any]:
        started = time.perf_counter()
        spam_prob = self._probabilities([text])[0]
        latency_ms = (time.perf_counter() - started) * 1000
        is_spam = spam_prob >= self.threshold
        label = "spam" if is_spam else "ham"
        confidence = spam_prob if is_spam else 1.0 - spam_prob
        return {
            "label": label,
            "is_spam": bool(is_spam),
            "confidence": round(float(confidence), 6),
            "probabilities": {
                "ham": round(float(1.0 - spam_prob), 6),
                "spam": round(float(spam_prob), 6),
            },
            "model_version": self.version,
            "latency_ms": round(latency_ms, 2),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        started = time.perf_counter()
        spam_probs = self._probabilities(texts)
        total_ms = (time.perf_counter() - started) * 1000
        per_item_ms = total_ms / max(len(texts), 1)
        results = []
        for spam_prob in spam_probs:
            is_spam = spam_prob >= self.threshold
            label = "spam" if is_spam else "ham"
            confidence = spam_prob if is_spam else 1.0 - spam_prob
            results.append(
                {
                    "label": label,
                    "is_spam": bool(is_spam),
                    "confidence": round(float(confidence), 6),
                    "probabilities": {
                        "ham": round(float(1.0 - spam_prob), 6),
                        "spam": round(float(spam_prob), 6),
                    },
                    "model_version": self.version,
                    "latency_ms": round(per_item_ms, 2),
                }
            )
        return results

    def model_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "model_version": self.version,
            "base_model": config.MODEL_NAME,
            "fine_tuned": True,
            "threshold": self.threshold,
            "max_length": config.MAX_LENGTH,
            "model_source": self.model_source,
            "labels": ["ham", "spam"],
        }
        if config.METRICS_PATH.exists():
            metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
            info["test_metrics"] = metrics.get("distilbert", {}).get("test")
        if config.SPLIT_STATS.exists():
            info["data"] = json.loads(config.SPLIT_STATS.read_text(encoding="utf-8"))
        return info
