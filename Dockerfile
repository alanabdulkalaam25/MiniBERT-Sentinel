FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/sentinel/.cache/huggingface

WORKDIR /app

# CPU-only torch comes from the PyTorch CPU index (see requirements.txt) so the
# image does not pull multi-gigabyte CUDA wheels.
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

RUN useradd --create-home --uid 1000 sentinel

COPY --chown=sentinel:sentinel src ./src
COPY --chown=sentinel:sentinel api ./api
COPY --chown=sentinel:sentinel demo ./demo
COPY --chown=sentinel:sentinel reports ./reports

RUN mkdir -p models data/processed && chown -R sentinel:sentinel /app

USER sentinel
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
