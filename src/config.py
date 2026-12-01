"""Central configuration for MiniBERT Sentinel.

Paths are resolved relative to the repository root so every script can be run
from any working directory. Hyperparameters here are the single source of truth
for training, evaluation, and serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_CORPUS = RAW_DIR / "uci" / "SMSSpamCollection"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
SPLIT_STATS = PROCESSED_DIR / "split_stats.json"

MODEL_DIR = MODELS_DIR / "distilbert-sentinel"
BASELINE_PATH = MODELS_DIR / "baseline_tfidf_lr.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
BASELINE_METRICS_PATH = REPORTS_DIR / "baseline_metrics.json"
THRESHOLD_PATH = REPORTS_DIR / "threshold.json"
TRAIN_LOG_PATH = REPORTS_DIR / "training_log.json"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.md"

MODEL_NAME = "distilbert-base-uncased"
MODEL_VERSION = "minibert-sentinel-v1"
HF_REPO_ID = "alanabdulkalaam25/minibert-sentinel"

LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {0: "ham", 1: "spam"}

SEED = 42
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2.0e-5
NUM_TRAIN_EPOCHS = 3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
FP16 = False  # CPU only

# Threshold policy: maximise F1 subject to a false-positive rate no higher than
# this value on the validation split. Blocking a real OTP/bank alert is worse
# than letting one spam message through, so FPR is a hard constraint.
MAX_ACCEPTABLE_FPR = 0.02
DEFAULT_THRESHOLD = 0.5

MAX_INPUT_CHARS = 2000
MAX_BATCH_SIZE = 64

SPLIT_FRACTIONS = (0.8, 0.1, 0.1)


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = SEED


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = MODEL_NAME
    max_length: int = MAX_LENGTH
    train_batch_size: int = TRAIN_BATCH_SIZE
    eval_batch_size: int = EVAL_BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    num_train_epochs: int = NUM_TRAIN_EPOCHS
    weight_decay: float = WEIGHT_DECAY
    warmup_ratio: float = WARMUP_RATIO
    fp16: bool = FP16
    seed: int = SEED
    output_dir: Path = field(default=MODEL_DIR)


def ensure_dirs() -> None:
    for path in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
