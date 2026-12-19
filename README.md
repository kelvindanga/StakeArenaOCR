# StakeArena eFootball OCR

FastAPI microservice that extracts text, bounding boxes and per-line confidence
from eFootball screenshots using PaddleOCR 3.x on CPU. It runs as a
non-root Docker container and exposes a small versioned HTTP API.

This milestone deliberately contains **no** match verification, no LLM and no
cloud OCR integration.

## API

| Method | Path            | Description                                      |
|--------|-----------------|--------------------------------------------------|
| POST   | `/api/v1/scan`  | Upload a PNG/JPG/JPEG screenshot and run OCR     |
| GET    | `/health`       | Liveness plus OCR readiness/version information  |

Interactive OpenAPI documentation is available at `http://localhost:8090/docs`.

### Scan a screenshot

```bash
curl -X POST http://localhost:8090/api/v1/scan \
  -F "file=@screenshot.png;type=image/png"
```

Response (abridged):

```json
{
  "success": true,
  "request_id": "6c4f1d...",
  "filename": "screenshot.png",
  "content_type": "image/png",
  "image": {
    "width": 1920,
    "height": 1080,
    "format": "PNG",
    "source_mode": "RGB",
    "size_bytes": 1843200
  },
  "ocr": {
    "engine": "PaddleOCR",
    "version": "3.8.0",
    "language": "en",
    "line_count": 38,
    "average_confidence": 0.9412,
    "processing_time_ms": 2871.4,
    "full_text": "FINAL SCORE\n...",
    "lines": [
      {
        "text": "FINAL SCORE",
        "confidence": 0.9871,
        "box": {
          "x_min": 812,
          "y_min": 74,
          "x_max": 1104,
          "y_max": 121,
          "width": 292,
          "height": 47,
          "points": [[812, 74], [1104, 74], [1104, 121], [812, 121]]
        }
      }
    ]
  }
}
```

All coordinates are pixels in the EXIF-corrected, uploaded image. `points`
preserves PaddleOCR's four-corner polygon; the axis-aligned fields are derived
from it.

### Errors

Errors always use the same envelope:

```json
{
  "success": false,
  "error": {
    "code": "invalid_image",
    "message": "File content is not a recognised PNG or JPEG image.",
    "request_id": "6c4f1d..."
  }
}
```

| Status | Code                     | Cause                                              |
|--------|--------------------------|----------------------------------------------------|
| 400    | `invalid_image`          | Empty/corrupt file, wrong actual format, too small |
| 413    | `image_too_large`        | Upload or decoded pixel limit exceeded             |
| 415    | `unsupported_media_type` | Content type is not PNG/JPEG                       |
| 422    | `validation_error`       | Missing `file` part or malformed multipart request |
| 500    | `ocr_processing_failed`  | PaddleOCR inference error                          |
| 503    | `ocr_not_ready`          | Engine is still starting up                        |

Accepted content types: `image/png`, `image/jpeg`, `image/jpg`.
`application/octet-stream` is tolerated for clients that cannot set a MIME type,
but the bytes must still decode as PNG or JPEG.

## Quick start (Docker Compose)

Prerequisites: Docker Desktop (Linux containers) or Docker Engine + Compose v2.

```bash
cp .env.example .env        # optional; every value has a default
docker compose up -d --build
docker compose ps
curl http://localhost:8090/health
```

The first start downloads the PP-OCR v6 detection and recognition models
(about 133 MB) into the named volume `stakearena-ocr-models`
(`/home/app/.paddlex` in the container). Depending on network speed this can
take a few minutes; the Compose health check allows a 300 second start period.
On the verified build the first start took ~82 s, and later starts reuse the
cached models and become healthy in ~5 s.

Host port 8090 maps to container port 8000. Change it with `HOST_PORT` in
`.env`. The container restarts automatically unless it was explicitly stopped
(`restart: unless-stopped`).

Useful commands:

```bash
docker compose logs -f ocr
docker compose restart ocr
docker compose down                    # keeps the model volume
docker compose down -v                 # also deletes the cached models
docker compose exec ocr du -sh /home/app/.paddlex
docker compose exec ocr id             # uid=10001(app)
```

### Use as a StakeArena backend sidecar

The ASP.NET backend at `../StakeArenaBE` runs this service on its internal
Compose network and exposes an authenticated proxy at `POST /api/ocr/scan`.
From `StakeArenaBE`:

```bash
docker compose up -d --build
curl -X POST http://localhost:5000/api/ocr/scan -H "Authorization: Bearer $TOKEN" \
  -F "file=@screenshot.png;type=image/png"
```

That Compose project owns the `stakearena-ocr` container and reuses the
`stakearena-ocr-models` volume, so stop this standalone stack before starting
the backend stack to avoid a container-name conflict.


## Online eFootball benchmark dataset

Two public Roboflow Universe projects are configured as optional benchmark sources:

- `efootballscoreboard/efootball-scoreboard`, version 7 (CC BY 4.0; 60 images).
- `enxaiet/efootball-analytics-ui`, version 1 (Public Domain; 105 images).

These projects provide object-detection annotations, not verified OCR transcripts.
The image importer therefore preserves the original COCO exports and creates
`ground_truth.template.json` files. Fill each `text` value with the exact visible
text from that screenshot before using CER/WER or exact-match scores. Do not treat
model-generated OCR output as ground truth.

Roboflow bulk export uses its official API and requires a Roboflow API key. Install
the optional dependency and set the key locally (do not commit it):

```bash
pip install -r requirements-datasets.txt
# PowerShell
$env:ROBOFLOW_API_KEY = "YOUR_ROBOFLOW_API_KEY"
# Bash
export ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
python scripts/download_public_datasets.py
```

To download only one source:

```bash
python scripts/download_public_datasets.py --dataset scoreboard
python scripts/download_public_datasets.py --dataset analytics-ui
```

The images are copied to `datasets/online/<dataset>/images/`; the untouched
Roboflow COCO export remains in `roboflow_export/`. A `source_manifest.csv`
records source filenames, dataset URLs and licenses. Review the source license
before redistributing any downloaded image.

### Score OCR against manually verified text

After filling a dataset's ground-truth template, run:

```bash
python scripts/benchmark_ocr.py datasets/online/scoreboard/images/ \
  --ground-truth datasets/online/scoreboard/ground_truth.template.json \
  --repeat 2 > scoreboard-benchmark.json
```

The report includes character error rate (CER), word error rate (WER), normalized
exact-match rate, latency and raw OCR text per image. Lower CER/WER is better;
exact-match rate should increase. The existing `--expected` substring mode remains
available for backward compatibility.

## Configuration

Settings are read from environment variables (and a local `.env`). See
`.env.example` for defaults.

| Variable                            | Default            | Purpose                                      |
|-------------------------------------|--------------------|----------------------------------------------|
| `HOST_PORT`                         | `8090`             | Host port mapped to container port 8000      |
| `LOG_LEVEL`                         | `INFO`             | JSON log verbosity                           |
| `MAX_UPLOAD_MB`                     | `15`               | Maximum upload size                          |
| `MAX_IMAGE_PIXELS`                  | `40000000`         | Maximum decoded width × height               |
| `MIN_IMAGE_DIMENSION`               | `16`               | Reject tiny images                           |
| `OCR_LANG`                          | `en`               | PaddleOCR language/model family              |
| `OCR_DEVICE`                        | `cpu`              | Paddle device; CPU only for this milestone   |
| `OCR_USE_DOC_ORIENTATION_CLASSIFY`  | `false`            | 180° page orientation model                  |
| `OCR_USE_DOC_UNWARPING`             | `false`            | Document unwarping model                     |
| `OCR_USE_TEXTLINE_ORIENTATION`      | `false`            | Text-line orientation model                  |
| `OCR_TEXT_DETECTION_MODEL_NAME`     | empty              | Optional explicit detection model            |
| `OCR_TEXT_RECOGNITION_MODEL_NAME`   | empty              | Optional explicit recognition model          |
| `OCR_TEXT_REC_SCORE_THRESH`         | `0.5`              | PaddleOCR recognition score threshold        |
| `OCR_MIN_CONFIDENCE`                | `0.5`              | Drop returned lines below this confidence    |
| `OCR_TEXT_DET_LIMIT_SIDE_LEN`       | empty              | Optional detection resize side length        |
| `OCR_TEXT_DET_LIMIT_TYPE`           | empty              | `max` or `min` resize strategy                |
| `OCR_TEXT_DET_THRESH`               | empty              | Optional detection pixel threshold           |
| `OCR_TEXT_DET_BOX_THRESH`           | empty              | Optional detection box threshold             |
| `OCR_TEXT_DET_UNCLIP_RATIO`         | empty              | Optional box expansion ratio                 |
| `OCR_CPU_THREADS`                   | `0`                | `paddle.set_num_threads`; 0 = Paddle default |
| `OCR_ENABLE_MKLDNN`                 | `false`            | Enable Paddle oneDNN; off avoids a PP-OCR PIR crash |
| `OCR_WARMUP_ON_STARTUP`             | `true`             | Run one inference during startup             |
| `OCR_MODEL_CACHE_DIR`               | `/home/app/.paddlex` | PaddleX model cache inside container       |
| `PADDLE_PDX_CACHE_HOME`             | `/home/app/.paddlex` | PaddleX's own cache override               |

### Tuning OCR for game screenshots

The defaults filter recognitions below `0.5` and use PaddleX's detection defaults
(`limit_type=min`, `limit_side_len=64`, `thresh=0.3`, `box_thresh=0.6`,
`unclip_ratio=1.5`). All optional detection values are passed through to
`PaddleOCR` only when set. Suggested starting points, to be validated against a
labelled set of real screenshots:

- Faint or tightly packed HUD text: `OCR_TEXT_DET_THRESH=0.25`,
  `OCR_TEXT_DET_BOX_THRESH=0.5`, `OCR_TEXT_DET_UNCLIP_RATIO=1.8`.
- Faster scans of large (4K) screenshots: `OCR_TEXT_DET_LIMIT_TYPE=max`,
  `OCR_TEXT_DET_LIMIT_SIDE_LEN=960` (may lose very small text).
- Fewer false positives: raise `OCR_MIN_CONFIDENCE`; if real stylised text is
  being dropped, lower it instead of trusting `average_confidence` alone.

Detection results are normalised into reading order (top-to-bottom rows,
left-to-right within a row), near-duplicate boxes are removed, and fragments in
the same row are joined with spaces in `full_text`.

To compare settings on your own screenshots, use the benchmark script. It reads
the current `.env` and can score required substrings from a JSON file:

```bash
python scripts/benchmark_ocr.py screenshots/ --expected expectations.json --repeat 2
```

## Local development without Docker

Use Python 3.10–3.12 (PaddlePaddle 3.3.1 publishes wheels for these versions;
there is no Windows wheel for Python 3.13). If your default interpreter is newer,
create the virtual environment with an older one, for example with `uv`:

```bash
uv venv --python 3.11 .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Set a writable cache for local runs, e.g. in .env:
#   OCR_MODEL_CACHE_DIR=./.paddlex
#   PADDLE_PDX_CACHE_HOME=./.paddlex

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Keep `OCR_ENABLE_MKLDNN=false` locally as well: PaddlePaddle 3.3.1 can fail on
the PP-OCR v6 CPU graph when its oneDNN path is enabled.

The service works on CPU without NVIDIA drivers. On machines without
PaddlePaddle (such as Python 3.13 on Windows), the HTTP layer can still be
developed and unit tested with `requirements-test.txt`, which installs only the
web/image stack and uses a fake OCR engine.

## Verified environment

The stack in this repository was built and exercised with:

| Component        | Verified value                     |
|------------------|------------------------------------|
| Container base   | `python:3.12-slim-bookworm`        |
| PaddlePaddle     | `3.3.1` (CPU)                      |
| PaddleOCR        | `3.8.0`                            |
| PaddleX          | `3.8.0` (`ocr-core` extra)         |
| OpenCV           | `opencv-contrib-python 4.10.0.84`  |
| Models           | `PP-OCRv6_medium_det` / `_rec`     |
| Model cache      | ~133 MB in `stakearena-ocr-models` |
| Runtime user     | `uid=10001(app)`, non-root         |
| Local runtime    | Python 3.11.16 on Windows, no Docker |

A cold start (model download included) took ~82 s; a restart with the cached
volume initialized the engine in ~2.5 s. The full test suite (unit + integration)
passed against this build. Non-Docker startup was also verified on Windows with
the local `.venv`: `/health` reported PaddleOCR 3.8.0 ready and
`/api/v1/scan` recognised the sample screenshot in ~2.6 s.

## Tests

Unit tests use a deterministic fake OCR engine and do not download models:

```bash
python -m venv .venv-test
.venv-test\Scripts\python -m pip install -r requirements-test.txt   # Windows
.venv-test\Scripts\python -m pytest
```

Integration tests require the Compose stack to be running and exercise the real
PaddleOCR engine, upload validation and model-cache persistence:

```bash
docker compose up -d --build
pytest -m integration
```

`test_model_cache_persists_across_restart` records the cached model files,
restarts only the `ocr` service, waits for `/health` and verifies that the
volume contents are unchanged.

## Design notes

- **One OCR instance per process.** `PaddleOcrService` is created at application
  startup, initialised in the FastAPI lifespan and reused across requests.
  Paddle's predictor is serialised with a lock; CPU inference is the bottleneck.
- **Startup fails fast.** If model download/initialisation fails, the process
  exits so restart policy and health checks surface the problem instead of
  serving broken traffic.
- **Validation is content-based.** MIME type, byte size, Pillow format detection,
  dimensions and declared-format consistency are all checked. EXIF orientation
  is applied before OCR.
- **Images are decoded once.** Pillow validates and normalises to RGB, OpenCV
  converts to the BGR layout PaddleOCR expects.
- **Output is normalised.** Overlapping boxes are deduplicated by IoU, lines are
  sorted into reading order, and same-row fragments are joined in `full_text`.
- **Logging is JSON.** Each request gets an `X-Request-ID` (caller-supplied or
  generated) which is included in structured logs and error bodies.
- **The Docker image is CPU-only and non-root.** A two-stage build keeps pip and
  build artefacts out of the runtime image. PaddleX validates the
  `opencv-contrib-python` distribution itself, so the regular (non-headless)
  wheel is kept and only `libgl1`/`libglib2.0-0` are added.
- **oneDNN is disabled by default.** PaddlePaddle 3.3.1 can raise
  `ConvertPirAttribute2RuntimeAttribute not support` on the PP-OCR v6 CPU
  graph. `OCR_ENABLE_MKLDNN=false` selects the plain Paddle executor, which was
  verified against the real models.

## Known limitations / next milestones

- CPU inference is used; GPU support requires a different PaddlePaddle image and
  is intentionally out of scope.
- A single uvicorn worker is used. Scaling out means running multiple containers,
  each with its own model cache and lock.
- PaddleOCR model downloads require outbound network access on the first start.
  In air-gapped environments, pre-populate the `stakearena-ocr-models` volume.
- PP-OCR may misread stylised eFootball fonts; match verification and an LLM are
  future milestones.
- oneDNN acceleration is off by default because of a PaddlePaddle 3.3.1 crash on
  the PP-OCR CPU graph; re-test before enabling `OCR_ENABLE_MKLDNN`.
