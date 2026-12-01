---
title: MiniBERT Sentinel
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
models:
  - alanabdulkalaam25/minibert-sentinel
---

# MiniBERT Sentinel

Fine-tuned DistilBERT classifier that flags spam/smishing-style SMS.

- **Model:** `alanabdulkalaam25/minibert-sentinel` (fine-tuned from `distilbert-base-uncased`)
- **Training data:** UCI SMS Spam Collection, deduplicated before an 80/10/10 stratified split
- **Decision threshold:** tuned on validation data to keep the false-positive rate low

## Limitations

Trained on 2012 UK English SMS. Not validated on WhatsApp/Hinglish, modern
smishing, or adversarial character substitution. Messages are truncated at 128
tokens. A false positive can block a legitimate OTP or bank alert, so this is a
signal — not a verdict. Inputs are processed in memory and not logged.

Cold start after idling on the free CPU tier is roughly 30 seconds.
