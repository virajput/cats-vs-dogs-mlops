# Cats-vs-Dogs inference service image (M2).
# python:3.11-slim keeps the image small while remaining fully compatible
# with the pinned CPU-only torch/torchvision wheels in requirements.txt.
FROM python:3.11-slim

WORKDIR /app

# System deps needed by Pillow/torch at runtime (libjpeg etc. are already
# vendored in the manylinux wheels, so only curl is needed here, for the
# container HEALTHCHECK below).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# CPU-only torch/torchvision from the official CPU wheel index keeps the
# image ~700MB smaller than the default (CUDA-enabled) PyPI wheels.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 torchvision==0.21.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY models/baseline_cnn.pt ./models/baseline_cnn.pt

ENV MODEL_PATH=/app/models/baseline_cnn.pt
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
