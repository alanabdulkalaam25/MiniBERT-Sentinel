import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def client():
    """Real app with the real fine-tuned model loaded once.

    Skips (rather than fails) when model weights are absent, e.g. a fresh
    clone before training. CI runs the data tests in that case.
    """
    from src import config

    if not (config.MODEL_DIR / "config.json").exists():
        pytest.skip("Fine-tuned model not present; run `python -m src.train` first.")

    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as test_client:
        yield test_client
