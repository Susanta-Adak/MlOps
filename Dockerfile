FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/home/app/.config

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
# Install CPU wheels before Ultralytics to avoid pulling CUDA libraries.
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0 torchvision==0.23.0

ADD --checksum=sha256:0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 --chmod=644 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt /app/yolo11n.pt

COPY pyproject.toml README.md ./
COPY src/mlops_yolo/ src/mlops_yolo/
RUN python -m pip install . && python -m pip check

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=30s --timeout=5s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"
CMD ["python", "-m", "uvicorn", "mlops_yolo.api:app", "--host", "0.0.0.0", "--port", "8000"]
