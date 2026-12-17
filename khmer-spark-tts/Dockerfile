# CPU-only image. Builds natively on arm64 (Apple Silicon) and amd64.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/app/vendor:/app/src \
    KHMER_LLM_DIR=/models \
    SPARK_CODEC_DIR=/models/spark-base \
    TTS_DEVICE=cpu \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# CPU builds of torch, installed first so that no CUDA packages are pulled in.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchaudio==2.5.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Spark-TTS inference code, vendored at a pinned commit (vendor/sparktts/VENDORED_FROM).
COPY vendor ./vendor
COPY src ./src

# Model weights are not baked into the image; mount them at /models (see docker-compose.yml).
EXPOSE 8000

CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
