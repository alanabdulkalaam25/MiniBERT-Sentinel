# MiniBERT Sentinel

**Flags spam/smishing-style SMS messages with a fine-tuned DistilBERT classifier — measured honestly against a strong TF-IDF baseline.**

[![CI](https://github.com/alanabdulkalaam25/minibert-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/alanabdulkalaam25/minibert-sentinel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Model](https://img.shields.io/badge/model-Hugging%20Face-yellow)](https://huggingface.co/alanabdulkalaam25/minibert-sentinel)
[![Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-pending-lightgrey)](https://huggingface.co/spaces/alanabdulkalaam25/minibert-sentinel)

> Status: model trained and evaluated locally; the Hugging Face Hub model repo and
> Gradio Space still need a human with an `HF_TOKEN` to publish them (see
> [Deployment](#deployment)).

## Problem

Smishing — phishing over SMS — is a real attack vector. Carriers and banks run
message filters that must catch scams without blocking legitimate OTPs and bank
alerts. This project fine-tunes DistilBERT on the UCI SMS Spam Collection,
evaluates it per class, and serves it behind a FastAPI endpoint and a Gradio
demo.

## Results (held-out test set)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | PR-AUC |
|---|---|---|---|---|---|
| Majority class (always ham) | 87.60% | — | — | — | — |
| TF-IDF + Logistic Regression | 97.48% | 88.06% | 92.19% | 90.08% | 97.27% |
| **DistilBERT (fine-tuned)** | **99.03%** | **98.36%** | **93.75%** | **96.00%** | **98.72%** |

Test set: 516 messages (452 ham / 64 spam), scored with the decision threshold
frozen on validation (no test-based tuning; the one operational rerun is
documented in `reports/metrics.json`). DistilBERT's threshold is **0.31**, chosen
to maximise validation F1 subject to a false-positive rate ≤ 2%; it produced
**1 false positive** (FPR 0.22%) and **4 false negatives** on test. ROC-AUC is
0.9952. Full numbers, the sweep, per-class report, and confusion matrix are in
`reports/metrics.json`.

The baseline is strong (PR-AUC 0.9727) but its precision is 10 points lower at
a similar recall. Note that these scores are lower than the 98–99% often quoted
for this corpus: deduplication removed 415 near-duplicate messages before
splitting, so the test set is harder and not inflated by leakage.

![Confusion matrix on the test set](reports/confusion_matrix.png)

### Training details

- 3 epochs, 774 steps, batch size 16, max length 128, lr 2e-5, warmup 10%.
- Environment: Python 3.14.10, PyTorch 2.15.0+cpu, transformers 5.24.1,
  scikit-learn 1.9.1, Windows 11, CPU only.
- transformers 5.24.1 removed `warmup_ratio`; the 10% ratio was converted to
  **77 warmup steps**, and the code detects `eval_strategy` vs the older
  `evaluation_strategy` argument instead of assuming a version.
- CPU wall time: **40m 47s** (2,447 s).
- Best checkpoint by validation F1 was epoch 1 (0.9760); epochs 2 and 3 did not
  improve, so the epoch-1 checkpoint was loaded for evaluation.
- Truncation at 128 tokens: **7 / 5,157 messages (0.136%)**. Median length is 19
  tokens, p99 is 76.
- Fine-tuned weights: 268 MB (`model.safetensors`).

## Demo

![MiniBERT Sentinel Gradio demo](reports/demo_screenshot.jpeg)

*Real screenshot of the local Gradio app: an obfuscated spam message scored
P(spam)=0.998 against the 0.31 threshold.*

## Architecture

```mermaid
flowchart LR
    A[UCI SMS Spam Collection<br/>5,574 raw messages] --> B[Dedupe<br/>normalize + drop 415 duplicates]
    B --> C[Stratified 80/10/10 split<br/>seed 42]
    C --> D[TF-IDF + Logistic Regression<br/>baseline]
    C --> E[Fine-tune DistilBERT<br/>weighted CE, early stopping]
    E --> F[Threshold tuning<br/>validation only]
    D --> G[Reports: metrics.json<br/>confusion matrix, PR curve]
    F --> G
    F --> H[FastAPI service<br/>load once at startup]
    F --> I[Gradio demo]
    G --> J[Model card + README]
```

## Data

| Step | Count |
|---|---|
| Raw rows in the UCI file | 5,574 (4,827 ham / 747 spam) |
| Rows loaded by the current parser | 5,572 (4,825 ham / 747 spam) — 2 messages merged by quote handling |
| Exact duplicates after lowercase + whitespace normalization | 415 (7.45%) |
| Rows after dedupe | 5,157 |
| Train / validation / test | 4,125 / 516 / 516 |
| Spam ratio in each split | 12.46% / 12.40% / 12.40% |

The UCI file contains 5,574 rows. The loader used for the shipped artifacts reads
5,572: pandas' default CSV quote handling merges two messages that begin with an
unmatched double quote (0.04% of the corpus, both ham). This does not change any
conclusion. The one-line fix is `quoting=csv.QUOTE_NONE`; because the processed
splits and every reported metric were produced from the 5,572-row load, the fix
must be followed by `make data && make train && make eval` rather than mixed with
the current numbers. Full evidence is in `reports/DATA_NOTES.md`.

Deduplication removes more spam than ham, so the post-dedupe spam ratio is
12.46%, not 13.4%. Splits are stratified on the post-dedupe data and no normalized
message appears in two splits (asserted by a test).

Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
Almeida, Gómez Hidalgo & Yamakami (2011). Downloaded from
`https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`.

## How to run

Three commands (PowerShell, from the repo root):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install torch --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt
python -m src.data; python -m src.baseline; python -m src.train; python -m src.evaluate
uvicorn api.main:app --port 8000
```

The Gradio demo runs with `python demo/app.py`. Or with Make:
`make data baseline train evaluate`, `make api`, `make demo`, `make test`.

## API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won a prize. Call now."}'
```

```json
{
  "label": "spam",
  "is_spam": true,
  "confidence": 0.998132,
  "probabilities": {"ham": 0.001868, "spam": 0.998132},
  "model_version": "minibert-sentinel-v1",
  "latency_ms": 42.91
}
```

Endpoints: `POST /predict`, `POST /predict/batch`, `GET /health`,
`GET /model-info`. Inputs are capped at 2,000 characters and rejected if empty.
Raw message text is never logged.

## Design decisions and tradeoffs

- **Fine-tuning, not from-scratch training.** The base checkpoint is
  `distilbert-base-uncased`; the whole checkpoint, including a newly initialized
  2-label head, is fine-tuned on this task. Calling this "training a model from
  scratch" would be false.
- **Dedupe before split.** 415 normalized duplicates would otherwise leak
  across train/test and inflate the scores.
- **Weighted cross-entropy.** Weights are inverse class frequency
  (`ham 0.249`, `spam 1.751` after normalization) because spam is ~12.5% of the
  data.
- **Threshold tuned on validation, not test.** The threshold maximises F1
  subject to a false-positive rate ≤ 2% on validation. A false positive can
  block an OTP or bank alert, which is worse than letting one spam through.
  The test set is scored with that frozen threshold; no test-based tuning.
- **Why DistilBERT.** 6 layers, ~66M parameters, ~60% faster than BERT-base on
  CPU while retaining ~97% of its GLUE performance. SMS are short; extra
  capacity would not help a CPU-served product.
- **Baseline included.** TF-IDF + logistic regression is strong on short text.
  Reporting it honestly keeps the comparison meaningful.
- **CPU-only PyTorch.** Installed from the PyTorch CPU index to avoid CUDA
  wheels.

## Limitations

- Training data is 2012 UK English SMS. Performance on WhatsApp, Hinglish,
  Japanese, or modern smishing is unmeasured.
- Adversarial character substitution (`sp@m`, `c0ngrats`) is not explicitly
  trained for. The demo's obfuscated example is caught at P(spam)=0.998, but a
  systematically obfuscated campaign can still evade the model.
- Messages are truncated at 128 tokens; the measured truncation rate is in
  `reports/metrics.json`.
- The shipped splits were produced from 5,572 of the 5,574 raw rows because two
  messages begin with an unmatched double quote and are merged by pandas' default
  parser. Both are ham, the effect on every metric is negligible, and the reason
  the fix was documented rather than hot-patched is in `reports/DATA_NOTES.md`.
- A false positive blocks a legitimate message. This is a statistical signal,
  not a phishing verdict, and should be combined with URL reputation and rules.
  In a manual probe (not part of the test set), a legitimate message — "Your
  verification code is 482913. Do not share it." — scored P(spam)=0.327 and was
  therefore flagged at the 0.31 threshold. That is exactly the failure mode the
  threshold policy is meant to expose and monitor.
- The dataset is public research data; it may contain real phone numbers.
  The API does not log message text.

## What I would do next

- Calibrate probabilities (temperature scaling) and report calibration curves.
- Add URL-reputation and sender-reputation features; ensemble with rules.
- Evaluate on a modern, multilingual smishing corpus, including Japanese
  (`tohoku-nlp/bert-base-japanese`), given the target market.
- Export to ONNX with dynamic int8 quantization and benchmark CPU latency.
- Add drift monitoring on the predicted-label distribution and a retraining
  cadence.
- Add token-attribution explanations (Captum/LIME) for analysts.

## Repository layout

```text
src/        config, data, baseline, train, evaluate, predictor
api/        FastAPI app, schemas, tests
demo/       Gradio app + Space files
reports/    metrics.json, PNGs, error analysis (real outputs)
models/     fine-tuned weights + baseline (gitignored)
```

## Deployment

Docker and docker-compose files are included. The build environment for this
repository did not have Docker installed, so the image was **not** built or
size-measured here.

Hugging Face publishing requires a token:

```powershell
$env:HF_TOKEN = "hf_..."
python -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='models/distilbert-sentinel', repo_id='alanabdulkalaam25/minibert-sentinel', repo_type='model')"
```

Then create a Gradio Space, upload `demo/app.py`, `demo/requirements.txt`, and
`demo/README.md`, and verify it in an incognito window.

## License and credit

Code: MIT. Dataset: UCI SMS Spam Collection, Almeida, Gómez Hidalgo & Yamakami
(2011) — see the UCI page for dataset licensing. Base model:
`distilbert-base-uncased` (Sanh et al., 2019), Apache-2.0.
