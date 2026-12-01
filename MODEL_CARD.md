# Model Card — MiniBERT Sentinel

## Model details

- **Name:** MiniBERT Sentinel (`minibert-sentinel-v1`)
- **Base model:** [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased)
  (Sanh et al., 2019), Apache-2.0
- **Method:** full fine-tuning of the pretrained checkpoint with a 2-label
  classification head. **This is not a model trained from scratch.**
- **Task:** binary text classification — `ham` (0) vs `spam` (1)
- **Language:** English (2012 UK SMS)
- **Parameters:** ~66M
- **Owner:** Alan Abdul Kalaam
- **Code:** this repository

## Intended use

- Demonstrate an end-to-end ML lifecycle: dedupe → split → fine-tune →
  evaluate → threshold tuning → deploy → model card.
- Flag likely spam/smishing-style SMS as **one signal** in a larger filter, with
  a human-review path for borderline messages.
- Educational and portfolio use.

## Out-of-scope use

- **Not a phishing verdict.** Do not auto-block or auto-delete messages on this
  score alone.
- Not validated for WhatsApp, RCS, email, social media, Hinglish, Japanese, or
  other languages.
- Not validated on modern smishing campaigns, business-email-compromise text, or
  adversarially obfuscated messages.
- Not for legal, financial, safety-critical, or law-enforcement decisions.
- Do not use to profile individuals or infer sensitive attributes.

## Training data

UCI SMS Spam Collection (Almeida, Gómez Hidalgo & Yamakami, 2011), 5,572 rows
in the downloaded archive. Preprocessing:

1. Lowercase + collapse whitespace **for duplicate detection only**; the
   original text is used for training.
2. Drop exact normalized duplicates **before splitting**: 5,572 → 5,157
   (415 removed, 7.45%).
3. Stratified 80/10/10 split, `random_state=42`: 4,125 / 516 / 516.
4. Post-dedupe spam ratio: 12.46% (train), 12.40% (validation), 12.40% (test).

No synthetic or generated examples were used. The test set was scored with the
threshold frozen on validation; no decision used test results.

## Hyperparameters

| Setting | Value |
|---|---|
| Max sequence length | 128 (measured truncation rate in `reports/metrics.json`) |
| Train batch size | 16 |
| Eval batch size | 32 |
| Learning rate | 2e-5 |
| Epochs | 3 (early stopping, patience 2 on validation F1) |
| Weight decay | 0.01 |
| Warmup | 10% of training steps |
| Loss | Weighted cross-entropy, inverse class frequency |
| Seed | 42 |
| Precision | fp32 (CPU) |

## Metrics

Held-out test set: 516 messages (452 ham / 64 spam), scored with the threshold
frozen on validation (no test-based tuning). Spam is the positive class.

| Metric | Value |
|---|---|
| Accuracy | 0.9903 |
| Precision (spam) | 0.9836 |
| Recall (spam) | 0.9375 |
| F1 (spam) | 0.9600 |
| ROC-AUC | 0.9952 |
| PR-AUC | 0.9872 |
| Decision threshold | 0.31 (validation F1, FPR ≤ 2%) |
| False-positive rate | 0.0022 (1 / 452 ham) |
| False-negative rate | 0.0625 (4 / 64 spam) |

Confusion matrix (rows = true, columns = predicted):

| | Predicted ham | Predicted spam |
|---|---|---|
| **True ham** | 451 | 1 |
| **True spam** | 4 | 60 |

Baseline comparison on the same test split:

| Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Majority class | 0.8760 | — | — | — | — |
| TF-IDF + Logistic Regression | 0.9748 | 0.8806 | 0.9219 | 0.9008 | 0.9727 |
| **DistilBERT (this model)** | **0.9903** | **0.9836** | **0.9375** | **0.9600** | **0.9872** |

Validation (516 messages, threshold 0.31): accuracy 0.9942, precision 1.0000,
recall 0.9531, F1 0.9760, FPR 0.0000.

Training: 3 epochs, 40m 47s on CPU; best checkpoint by validation F1 was epoch
1 (0.9760); epochs 2 and 3 did not improve. Truncation at 128 tokens affected
7 of 5,157 messages (0.136%).

Reproduce with `python -m src.evaluate`; raw numbers and the full threshold
sweep are in `reports/metrics.json`.

## Limitations

- **Domain:** 2012 UK English SMS. Not validated on WhatsApp/Hinglish or modern
  smishing.
- **Adversarial substitution:** `sp@m`, `c0ngrats`, spacing tricks, and
  homoglyphs can evade a subword model.
- **Very short messages:** "Call me" style texts carry little signal.
- **Truncation:** messages longer than 128 tokens are truncated (measured rate
  reported).
- **Sarcasm and legitimate promotions:** ham messages that look promotional can
  be false positives.
- **Label noise:** the public corpus has coarse `ham`/`spam` labels and no
  campaign metadata.

## Ethical considerations

- SMS can contain PII (phone numbers, OTPs, bank details). The API never logs
  raw message text and does not persist requests.
- **False positives block legitimate messages.** A missed OTP or bank alert can
  cause real harm, so the decision threshold is tuned with a false-positive-rate
  constraint. The threshold is configurable.
- Dataset bias: UK English, 2012, particular spam campaigns; performance will
  differ across populations and time.
- The model can be wrong confidently; expose probabilities and a review path.

## How to use

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

repo = "alanabdulkalaam25/minibert-sentinel"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo)
model.eval()

text = "Congratulations! You have won a prize. Call now to claim."
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
spam_prob = float(probs[1])
print(spam_prob)  # compare against the threshold in reports/threshold.json
```

## Citation

```bibtex
@inproceedings{almeida2011contributions,
  title={Contributions to the Study of SMS Spam Filtering: New Collection and Results},
  author={Almeida, Tiago A. and G{\'o}mez Hidalgo, Jos{\'e} Mar{\'i}a and Yamakami, Akebo},
  booktitle={Proceedings of the 11th ACM Symposium on Document Engineering},
  year={2011}
}
```
