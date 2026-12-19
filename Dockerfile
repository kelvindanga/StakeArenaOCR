# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Dependency stage
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS deps

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# libgomp is required by Paddle's CPU kernels. libgl1/libglib2.0-0 are required
# by the opencv-contrib-python wheel that PaddleX installs (and validates by
# distribution name at OCR pipeline creation time).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt /tmp/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_NO_CACHE_DIR=0 pip install --upgrade pip \
    && PIP_NO_CACHE_DIR=0 pip install -r /tmp/requirements.txt \
    && python -c "import cv2, numpy, paddle, paddleocr; print('cv2', cv2.__version__, 'numpy', numpy.__version__, 'paddle', paddle.__version__, 'paddleocr', paddleocr.__version__)"

# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:${PATH}" \
    HOME=/home/app \
    APP_ENV=production \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    # PaddleX downloads official models below this directory.
    PADDLE_PDX_CACHE_HOME=/home/app/.paddlex \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# libgomp is required by the Paddle CPU kernels; libgl1/libglib2.0-0 are needed
# by the opencv-contrib-python wheel. Everything else is provided by the
# manylinux wheels; no compilers, curl, or full GUI stack are installed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=deps /opt/venv /opt/venv

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /home/app/.paddlex /app \
    && chown -R app:app /home/app /app

WORKDIR /app

COPY --chown=app:app app ./app

USER app

EXPOSE 8000

# Compose defines its own (longer start_period) healthcheck; this one keeps the
# image self-contained when run with plain `docker run`.
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
