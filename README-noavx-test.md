# No-AVX CPU compatibility image

This directory contains the Docker build used to fix the `SIGILL` / exit 132 crash of the PaddleOCR service on a CPU without AVX support (for example, `QEMU Virtual CPU version 2.5+`).

It does **not** change the production image or the running backend.

## Why this exists

`requirements.txt` pins `paddlepaddle==3.3.1`. The official Linux PyPI wheel for current PaddlePaddle 3.x is built against AVX/MKL/oneDNN:

- `libpaddle.so` from the PyPI wheel contains AVX/AVX2/AVX-512 code paths.
- Official Paddle docs state that current CPU wheels require AVX and that no-AVX packages are no longer published.
- `WITH_MKL=OFF` alone is not sufficient: `WITH_AVX` controls AVX intrinsics, and unrelated prebuilt components (MKL/oneDNN/XBYAK) also contain AVX code.
- Installing an old 2.x no-AVX wheel would be a blind downgrade and may not match the pinned `paddleocr==3.8.0` / `paddlex[ocr-core]==3.8.0` APIs.

The no-AVX image builds the same pinned PaddlePaddle version (`3.3.1`) from source with:

- `WITH_AVX=OFF`
- `WITH_MKL=OFF`
- `WITH_ONEDNN=OFF`
- `WITH_XBYAK=OFF`
- `WITH_UNITY_BUILD=OFF`

`WITH_SYSTEM_BLAS` is left off on purpose: on Debian no system BLAS is found by Paddle's cmake/cblas.cmake, so Paddle's external project builds OpenBLAS as a **static** library (under `build/third_party/install/openblas`). A static OpenBLAS needs no runtime `.so`, so the runtime image does not need OpenBLAS/LAPACKE packages.

The source build uses a `python:3.12-slim-bookworm` builder stage with `build-essential`, `cmake`, `git`, `gfortran`, `ninja-build`, and `patchelf`.

All application versions, endpoints, schemas, OCR logic, model config, and environment variables stay identical to production. Only the source of the `paddlepaddle` wheel differs.

## Files added

- `Dockerfile.noavx-test` — no-AVX multi-stage image; the GitHub Actions workflow now uses this file.
- `requirements-noavx.txt` — production requirements minus the PyPI `paddlepaddle` wheel.
- `.github/workflows/stakearena-ocr-deploy.yml` — changed `file:` from `./Dockerfile` to `./Dockerfile.noavx-test` and allowed 360 minutes for the source build.

The original production `Dockerfile`, `requirements.txt`, `docker-compose.yml`, and `app/` are unchanged. The existing model volume is never removed.

## 1. Copy files to the VPS

From the repository root:

```bash
scp Dockerfile.noavx-test requirements-noavx.txt \
  user@VPS:/opt/stakearena-ocr/
```

## 2. Build the separate no-AVX image (on the VPS)

```bash
cd /opt/stakearena-ocr
docker build -f Dockerfile.noavx-test \
  -t ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test \
  .
```

This can take a long time because PaddlePaddle is compiled from source. It does not overwrite `ghcr.io/kelvindanga/stakearenaocr:latest` or any existing container/volume.

## 3. Verify inside the test image

Confirm Paddle imports and passes its own CPU check. The check may fail on no-AVX CPUs for unrelated operators; if it does, capture the exact failing operator before drawing conclusions.

```bash
docker run --rm \
  ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test \
  python -c "import paddle; print(paddle.__version__); paddle.utils.run_check()"
```

Initialize the pinned PaddleOCR version with the same default kwargs used by `app/ocr_service.py`:

```bash
docker run --rm \
  ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test \
  python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='en', device='cpu', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, text_rec_score_thresh=0.0, enable_mkldnn=False); print('PaddleOCR init OK')"
```

Confirm the wheel in the image has no AVX instruction requirement in `libpaddle.so`:

```bash
docker run --rm \
  --entrypoint sh \
  ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test \
  -c "objdump -d \$(find /usr/local/lib/python3.12/site-packages/paddle -name 'libpaddle*.so*' | head -1) | grep -E '\b(vzeroupper|vaddps|vmulps|vfmadd)' | head"
```

An empty result is expected for a no-AVX build. (`binutils` is installed in the test image for this check.)

## 4. Verify the HTTP service and a real scoreboard image

Start the test container on a different host port, reusing the existing model volume read-only first:

```bash
docker run -d --name stakearena-ocr-noavx-test \
  --network stakearena-ocr_default \
  -p 18091:8000 \
  -e OCR_MODEL_CACHE_DIR=/home/app/.paddlex \
  -e PADDLE_PDX_CACHE_HOME=/home/app/.paddlex \
  -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  -v stakearena-ocr-models:/home/app/.paddlex \
  ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test
```

Check health:

```bash
curl -fsS http://127.0.0.1:18091/health
```

Post a real scoreboard screenshot:

```bash
curl -fsS -X POST http://127.0.0.1:18091/api/v1/scan \
  -F "file=@/path/to/scoreboard.png;type=image/png"
```

Watch logs during the request:

```bash
docker logs -f stakearena-ocr-noavx-test
```

Stop/remove the test container when finished:

```bash
docker rm -f stakearena-ocr-noavx-test
```

## 5. Production deployment

The GitHub Actions workflow now builds `Dockerfile.noavx-test`, pushes both
`:latest` and `:<github.sha>`, and deploys `:<github.sha>` to the independent OCR
stack. A normal push or manual dispatch to `main` is enough.

Manual promotion of the locally tested image is optional. The bootstrap compose
file hardcodes the repository name and only varies the tag, so set `IMAGE_TAG`,
not `IMAGE`:

```bash
printf '%s' "$GHCR_TOKEN" | docker login ghcr.io --username "$GHCR_USERNAME" --password-stdin
docker tag ghcr.io/kelvindanga/stakearenaocr:cpu-noavx-test \
  ghcr.io/kelvindanga/stakearenaocr:cpu-noavx
docker push ghcr.io/kelvindanga/stakearenaocr:cpu-noavx

cd /opt/stakearena-ocr
IMAGE_TAG=cpu-noavx \
  docker compose --env-file .env -p stakearena-ocr pull ocr
IMAGE_TAG=cpu-noavx \
  docker compose --env-file .env -p stakearena-ocr up -d --no-deps --force-recreate ocr
docker logout ghcr.io
```

Confirm:

```bash
cd /opt/stakearena-ocr
docker compose --env-file .env -p stakearena-ocr ps ocr
docker compose --env-file .env -p stakearena-ocr logs --tail=100 ocr
curl -fsS "http://127.0.0.1:$(grep '^HOST_PORT=' .env | cut -d= -f2)/health"
```

Do **not** remove `stakearena-ocr-models` or any other volume.

## Rollback

After a workflow run, `:latest` also points to the no-AVX image, so do not use
`latest` to roll back to the old crashing build. Use the previous commit SHA
that was deployed before this change:

```bash
cd /opt/stakearena-ocr
IMAGE_TAG=<previous-commit-sha> \
  docker compose --env-file .env -p stakearena-ocr up -d --no-deps --force-recreate ocr
```

If you promoted the manual `:cpu-noavx` tag and need to revert to the old image,
use its old SHA tag instead of `latest`.
