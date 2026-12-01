"""API tests using FastAPI's TestClient against the real fine-tuned model.

The fixture in the repository-root conftest.py loads the model once per
session and skips when weights are absent.
"""

from __future__ import annotations

from src import config


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == config.MODEL_VERSION


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["fine_tuned"] is True
    assert body["labels"] == ["ham", "spam"]
    assert 0.0 < body["threshold"] < 1.0
    assert body["test_metrics"] is not None


def test_predict_spam(client):
    response = client.post(
        "/predict",
        json={"text": "Congratulations! You have won a 1000 cash prize. Call now to claim."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"spam", "ham"}
    assert body["is_spam"] is (body["label"] == "spam")
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"ham", "spam"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-5
    assert body["model_version"] == config.MODEL_VERSION
    assert body["latency_ms"] >= 0


def test_predict_ham(client):
    response = client.post("/predict", json={"text": "See you at the library at 6 pm."})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"ham", "spam"}
    assert body["probabilities"]["spam"] >= 0.0


def test_empty_input_rejected(client):
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400


def test_whitespace_input_rejected(client):
    response = client.post("/predict", json={"text": "   \n\t "})
    assert response.status_code == 400


def test_over_length_input_rejected(client):
    response = client.post("/predict", json={"text": "a" * (config.MAX_INPUT_CHARS + 1)})
    assert response.status_code == 400


def test_batch_endpoint(client):
    response = client.post(
        "/predict/batch",
        json={"texts": ["Win a free iPhone now!", "Lunch at 1?", "URGENT: claim your prize"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 3
    for item in body:
        assert set(item) >= {"label", "is_spam", "confidence", "probabilities"}


def test_batch_empty_rejected(client):
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 400


def test_batch_over_limit_rejected(client):
    response = client.post(
        "/predict/batch",
        json={"texts": ["hello"] * (config.MAX_BATCH_SIZE + 1)},
    )
    assert response.status_code == 400


def test_missing_text_field_rejected(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422
