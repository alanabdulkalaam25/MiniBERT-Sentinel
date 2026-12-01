"""Gradio demo for MiniBERT Sentinel (Hugging Face Space entry point).

Self-contained so the Space only needs app.py + requirements.txt + README.md.
The model is pulled from the Hugging Face Hub at startup; if a local
models/distilbert-sentinel exists it is used instead (local development).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "alanabdulkalaam25/minibert-sentinel")
MODEL_VERSION = "minibert-sentinel-v1"
MAX_LENGTH = 128
DEFAULT_THRESHOLD = 0.5
LOCAL_DIR = Path(__file__).resolve().parents[1] / "models" / "distilbert-sentinel"

_state: dict = {}


def _load_threshold() -> float:
    local = Path(__file__).resolve().parents[1] / "reports" / "threshold.json"
    if local.exists():
        return float(json.loads(local.read_text(encoding="utf-8"))["chosen_threshold"])
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MODEL_ID, "threshold.json")
        return float(json.loads(Path(path).read_text(encoding="utf-8"))["chosen_threshold"])
    except Exception:
        return DEFAULT_THRESHOLD


def _load() -> None:
    if _state:
        return
    source = str(LOCAL_DIR) if (LOCAL_DIR / "config.json").exists() else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    _state.update(
        tokenizer=tokenizer,
        model=model,
        threshold=_load_threshold(),
        source=source,
    )


def classify(text: str):
    if not text or not text.strip():
        return {}, "Please enter a message."
    _load()
    tokenizer = _state["tokenizer"]
    model = _state["model"]
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
    )
    with torch.no_grad():
        probs = torch.softmax(model(**encoded).logits, dim=-1)[0]
    spam_prob = float(probs[1])
    is_spam = spam_prob >= _state["threshold"]
    decision = "spam" if is_spam else "ham"
    confidence = spam_prob if is_spam else 1.0 - spam_prob
    note = (
        f"**Decision: {decision.upper()}** — confidence {confidence:.1%}, "
        f"P(spam) = {spam_prob:.3f}, threshold = {_state['threshold']:.2f}.\n\n"
        "Threshold was tuned on validation data to keep false positives low. "
        "This is a statistical signal, not a phishing verdict."
    )
    return {"spam": spam_prob, "ham": 1.0 - spam_prob}, note


EXAMPLES = [
    ["Congratulations! You have won a £1,000 cash prize. Call 09061701461 now to claim."],
    ["Hey, are we still meeting at the library at 6? I'll bring the notes."],
    ["C0ngratulati0ns! U have w0n a £1000 prize. Txt CLAIM to 87121 n0w."],
]

LIMITATIONS = (
    "**Limitations:** trained on 2012 UK English SMS; not validated on "
    "WhatsApp/Hinglish, modern smishing, or adversarial character substitution. "
    "Messages are truncated at 128 tokens. False positives can block legitimate "
    "OTP/bank alerts — the decision threshold is deliberately conservative. "
    "Inputs are processed in memory and not logged."
)

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        label="Message",
        placeholder="Paste an SMS-style message...",
        lines=4,
        max_lines=10,
    ),
    outputs=[
        gr.Label(num_top_classes=2, label="Model probabilities"),
        gr.Markdown(),
    ],
    examples=EXAMPLES,
    title="MiniBERT Sentinel",
    description=(
        "A fine-tuned **DistilBERT** classifier that flags spam/smishing-style SMS. "
        "It was fine-tuned on the UCI SMS Spam Collection (5,572 messages, "
        "deduplicated before splitting)."
    ),
    article=LIMITATIONS,
    flagging_mode="never",
)


if __name__ == "__main__":
    demo.launch()
