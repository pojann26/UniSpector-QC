# UniSpector-QC Production Container
# Compatible with Hugging Face Spaces (port 7860), Render, Railway, and local Docker.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# System libraries for OpenCV, video encoding (H.264 via ffmpeg), and runtime health
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY dataset/ ./dataset/
COPY weights/ ./weights/

# Ensure runtime directories exist and are writable (important for Hugging Face Spaces non-root UID 1000)
RUN mkdir -p /app/weights /tmp/unispector_outputs /tmp/Ultralytics && \
    chmod -R 777 /app/weights /tmp/unispector_outputs /tmp/Ultralytics

# Pre-download pretrained yolo11n.pt fallback into the image so cold starts are instant
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
