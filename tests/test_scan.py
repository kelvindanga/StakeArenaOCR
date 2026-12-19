"""HTTP tests for POST /api/v1/scan."""

from __future__ import annotations

import pytest

from app.errors import OcrProcessingError
from tests.conftest import FakeOcrService, make_image


def _upload(client, payload: bytes, *, filename="screenshot.png", content_type="image/png"):
    return client.post(
        "/api/v1/scan",
        files={"file": (filename, payload, content_type)},
    )


def test_scan_png_returns_structured_json(client, fake_ocr):
    response = _upload(client, make_image())

    assert response.status_code == 200, response.text
    body = response.json()

    assert body["success"] is True
    assert body["filename"] == "screenshot.png"
    assert body["content_type"] == "image/png"
    assert body["image"]["format"] == "PNG"
    assert body["image"]["width"] == 400
    assert body["image"]["height"] == 200
    assert body["image"]["size_bytes"] > 0

    ocr = body["ocr"]
    assert ocr["engine"] == "FakeOCR"
    assert ocr["version"] == "9.9.9"
    assert ocr["language"] == "en"
    assert ocr["line_count"] == 2
    assert ocr["average_confidence"] == pytest.approx((0.98 + 0.91) / 2, abs=1e-6)
    assert ocr["full_text"] == "FINAL SCORE\nStakeArena 2 - 1 Rivals"
    assert ocr["processing_time_ms"] >= 0

    first = ocr["lines"][0]
    assert first["text"] == "FINAL SCORE"
    assert first["confidence"] == pytest.approx(0.98)
    assert first["box"] == {
        "x_min": 20,
        "y_min": 12,
        "x_max": 180,
        "y_max": 44,
        "width": 160,
        "height": 32,
        "points": [[20, 12], [180, 12], [180, 44], [20, 44]],
    }
    assert fake_ocr.scan_calls == [(400, 200)]
    assert response.headers["X-Request-ID"] == body["request_id"]


@pytest.mark.parametrize(
    ("fmt", "content_type", "expected_format"),
    [
        ("JPEG", "image/jpeg", "JPEG"),
        ("JPEG", "image/jpg", "JPEG"),
        ("PNG", "application/octet-stream", "PNG"),
    ],
)
def test_scan_accepts_supported_formats(client, fmt, content_type, expected_format):
    response = _upload(
        client,
        make_image(fmt=fmt),
        filename=f"shot.{fmt.lower()}",
        content_type=content_type,
    )

    assert response.status_code == 200, response.text
    assert response.json()["image"]["format"] == expected_format


def test_scan_sanitises_filename(client):
    response = _upload(client, make_image(), filename="..\\..\\evil.png")

    assert response.status_code == 200
    assert response.json()["filename"] == "evil.png"


def test_scan_applies_exif_orientation(client):
    payload = make_image(size=(100, 50), exif_orientation=6)

    response = _upload(client, payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["image"]["width"], body["image"]["height"]) == (50, 100)


def test_scan_returns_empty_result_when_no_text(client, fake_ocr):
    fake_ocr.lines = []

    response = _upload(client, make_image(text=""))

    assert response.status_code == 200
    body = response.json()
    assert body["ocr"]["line_count"] == 0
    assert body["ocr"]["full_text"] == ""
    assert body["ocr"]["average_confidence"] is None
    assert body["ocr"]["lines"] == []


def test_scan_rejects_unsupported_content_type(client):
    response = _upload(
        client,
        make_image(),
        filename="notes.txt",
        content_type="text/plain",
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_scan_rejects_content_type_mismatch(client):
    response = _upload(
        client,
        make_image(fmt="PNG"),
        filename="actually-a-png.jpg",
        content_type="image/jpeg",
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_scan_rejects_corrupt_image(client):
    response = _upload(
        client,
        b"\x89PNG\r\n\x1a\nthis is not a real png",
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_scan_rejects_empty_upload(client):
    response = _upload(client, b"")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_scan_rejects_unsupported_actual_format(client):
    response = _upload(
        client,
        make_image(fmt="GIF"),
        filename="animation.png",
        content_type="image/png",
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_scan_rejects_oversized_file(client):
    payload = b"\x89PNG\r\n\x1a\n" + b"0" * (1024 * 1024 + 10)

    response = _upload(client, payload)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_too_large"


def test_scan_rejects_too_many_pixels(client):
    response = _upload(client, make_image(size=(1200, 1200)))

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_too_large"


def test_scan_rejects_tiny_image(client):
    response = _upload(client, make_image(size=(4, 4)))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_scan_rejects_missing_file(client):
    response = client.post("/api/v1/scan")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_scan_returns_503_when_ocr_not_ready(settings, fake_ocr):
    from fastapi.testclient import TestClient

    from app.main import create_app

    fake_ocr.ready_after_init = False
    application = create_app(settings=settings, ocr_service=fake_ocr)
    with TestClient(application) as test_client:
        response = test_client.post(
            "/api/v1/scan",
            files={"file": ("shot.png", make_image(), "image/png")},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ocr_not_ready"


def test_scan_returns_500_when_ocr_fails(client, fake_ocr):
    fake_ocr.error = OcrProcessingError("simulated inference failure")

    response = _upload(client, make_image())

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "ocr_processing_failed"
    assert body["error"]["request_id"]


def test_scan_uses_fake_engine_and_counts_scans(client, fake_ocr):
    _upload(client, make_image())
    _upload(client, make_image())

    assert fake_ocr.total_scans == 2
    health = client.get("/health").json()
    assert health["ocr"]["total_scans"] == 2


def test_scan_logging_at_info_does_not_collide_with_logrecord_fields(
    settings, fake_ocr
):
    """Regression test: an `extra` key must not shadow LogRecord attributes.

    The unit suite normally runs at WARNING level, where the endpoint's
    `logger.info(...)` call is skipped; production runs at INFO and would fail
    with ``KeyError: "Attempt to overwrite 'filename' in LogRecord"``.
    """
    from fastapi.testclient import TestClient

    from app.main import create_app

    info_settings = settings.model_copy(update={"log_level": "INFO"})
    application = create_app(settings=info_settings, ocr_service=fake_ocr)
    with TestClient(application) as test_client:
        response = _upload(test_client, make_image())

    assert response.status_code == 200, response.text
