FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NEXUS_ONNX_DIR=/models/minilm

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt huggingface_hub==0.27.0

# Bake the embedding model into the image: first request must not pay a 90MB download.
RUN python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs("/models/minilm", exist_ok=True)
for f in ("onnx/model.onnx", "tokenizer.json"):
    p = hf_hub_download("sentence-transformers/all-MiniLM-L6-v2", f)
    dst = "/models/minilm/" + os.path.basename(f)
    shutil.copy(p, dst)
print("model ready", os.listdir("/models/minilm"))
PY

COPY app ./app
COPY db ./db
COPY web ./web
COPY docs ./docs

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-keep-alive 75"]
