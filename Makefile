# MiniBERT Sentinel — Windows-friendly Makefile.
# Uses the project virtualenv; override PYTHON if you use another interpreter.
PYTHON ?= .venv/Scripts/python.exe
PORT ?= 8000

.PHONY: setup data baseline train evaluate api demo test docker-build docker-up clean

setup:
	python -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m src.data

baseline:
	$(PYTHON) -m src.baseline

train:
	$(PYTHON) -m src.train

evaluate:
	$(PYTHON) -m src.evaluate

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port $(PORT)

demo:
	$(PYTHON) demo/app.py

test:
	$(PYTHON) -m pytest -q

docker-build:
	docker build -t minibert-sentinel:local .

docker-up:
	docker compose up --build

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('models/checkpoints', '.pytest_cache')]"
