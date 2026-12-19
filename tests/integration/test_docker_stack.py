"""Integration tests against a running docker compose stack.

Run with:
    docker compose up -d --build
    pytest -m integration

The model-cache test restarts the `ocr` service and verifies that the
persistent volume still holds the downloaded models.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

pytestmark = pytest.mark.integration

BASE_URL = os.environ.get("OCR_BASE_URL", "http://127.0.0.1:8090")
COMPOSE_DIR = Path(os.environ.get("OCR_COMPOSE_DIR", Path(__file__).resolve().parents[2]))


def _compose(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "compose", *args],
        cwd=COMPOSE_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def _screenshot() -> bytes:
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.text((80, 120), "FINAL SCORE", fill="black", font=_font(72))
    draw.text((80, 260), "StakeArena 2 - 1 Rivals", fill="black", font=_font(56))
    draw.text((80, 380), "Possession 58%", fill="black", font=_font(56))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _wait_for_health(timeout: float = 420.0) -> dict:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{BASE_URL}/health", timeout=10)
            if response.status_code == 200:
                return response.json()
        except Exception as exc:  # pragma: no cover - depends on stack state
            last_error = exc
        time.sleep(2)
    raise AssertionError(f"stack did not become healthy: {last_error}")


def _cache_stats() -> dict:
    script = (
        "import json, os\n"
        "root = '/home/app/.paddlex'\n"
        "count = 0\n"
        "total = 0\n"
        "files = []\n"
        "for dirpath, _, filenames in os.walk(root):\n"
        "    for name in filenames:\n"
        "        path = os.path.join(dirpath, name)\n"
        "        try:\n"
        "            stat = os.stat(path)\n"
        "        except OSError:\n"
        "            continue\n"
        "        if '/official_models/' in path.replace(os.sep, '/'):\n"
        "            count += 1\n"
        "            total += stat.st_size\n"
        "            files.append(os.path.relpath(path, root))\n"
        "print(json.dumps({'count': count, 'bytes': total, 'files': sorted(files)}))\n"
    )
    completed = _compose("exec", "-T", "ocr", "python", "-c", script)
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def http() -> httpx.Client:
    with httpx.Client(base_url=BASE_URL, timeout=180) as client:
        yield client


def test_health_endpoint(http: httpx.Client):
    response = http.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ocr"]["ready"] is True
    assert body["ocr"]["version"].startswith("3.")
    assert body["ocr"]["model_cache_dir"] == "/home/app/.paddlex"


def test_ocr_returns_structured_json(http: httpx.Client):
    response = http.post(
        "/api/v1/scan",
        files={"file": ("screenshot.png", _screenshot(), "image/png")},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["image"]["width"] == 1280
    assert body["image"]["height"] == 720
    assert body["ocr"]["line_count"] >= 2
    assert "FINAL" in body["ocr"]["full_text"].upper()
    assert "STAKEARENA" in body["ocr"]["full_text"].upper()
    for line in body["ocr"]["lines"]:
        assert 0.0 <= line["confidence"] <= 1.0
        assert line["box"]["width"] >= 0
        assert len(line["box"]["points"]) == 4


def test_invalid_upload_is_rejected(http: httpx.Client):
    response = http.post(
        "/api/v1/scan",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_unsupported_upload_is_rejected(http: httpx.Client):
    response = http.post(
        "/api/v1/scan",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 415


def test_model_cache_persists_across_restart():
    pytest.importorskip("subprocess")
    before = _cache_stats()
    assert before["count"] > 0, "models were not downloaded into the cache volume"

    _compose("restart", "ocr", timeout=180)
    _wait_for_health()

    after = _cache_stats()
    assert after["count"] >= before["count"]
    assert after["bytes"] >= before["bytes"]
    # A restart must not re-download models: the set of cached files is stable.
    assert set(before["files"]).issubset(set(after["files"]))
