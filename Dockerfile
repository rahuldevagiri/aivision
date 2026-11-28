# AnnotateAI: the web app and its AI models in one container.
#   docker compose up                    (CPU, works on any computer)
#   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   (NVIDIA GPU)
FROM python:3.11-slim

# PyTorch first, on its own: the CPU build by default (small, runs anywhere).
# The GPU compose file passes the CUDA build instead.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url ${TORCH_INDEX}

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend backend
COPY templates templates

# Data (database, images, trained models) and the downloaded model weights live in
# volumes (see docker-compose.yml), so they survive restarts and rebuilds.
ENV DATA_DIR=/app/data \
    HF_HOME=/cache/huggingface \
    PRELOAD_MODELS=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
