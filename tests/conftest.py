"""Shared fixtures for the OCR service test suite."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.main import create_app
from app.ocr_service import OcrLine


class FakeOcrService:
    """Deterministic OCR engine double; keeps HTTP tests fast and portable."""

    engine_name = "FakeOCR"
    version = "9.9.9"

    def __init__(self, lines: list[OcrLine] | None = None) -> None:
        self.ready = False
        self.ready_after_init = True
        self.error: Exception | None = None
        self.lines = lines if lines is not None else [
            OcrLine(text="FINAL SCORE", confidence=0.98, points=[(20, 12), (180, 12), (180, 44), (20, 44)]),
            OcrLine(text="StakeArena 2 - 1 Rivals", confidence=0.91, points=[(20, 60), (300, 60), (300, 92), (20, 92)]),
        ]
        self.total_scans = 0
        self.last_processing_time_ms: float | None = None
        self.initialized_at = None
        self.scan_calls: list[tuple[int, int]] = []

    def initialize(self) -> None:
        self.ready = self.ready_after_init

    def scan(self, bgr_image, *, width: int, height: int) -> list[OcrLine]:
        self.scan_calls.append((width, height))
        self.total_scans += 1
        self.last_processing_time_ms = 1.23
        if self.error is not None:
            raise self.error
        return list(self.lines)

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "engine": self.engine_name,
            "version": self.version,
            "language": "en",
            "device": "cpu",
            "model_cache_dir": "/tmp/paddlex",
            "initialized_at": self.initialized_at,
            "total_scans": self.total_scans,
            "last_processing_time_ms": self.last_processing_time_ms,
        }


def make_image(
    fmt: str = "PNG",
    size: tuple[int, int] = (400, 200),
    *,
    text: str = "FINAL SCORE 2 - 1",
    exif_orientation: int | None = None,
) -> bytes:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, max(2, size[1] // 3)), text, fill="black")
    buffer = io.BytesIO()
    kwargs: dict = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        log_level="WARNING",
        max_upload_mb=1,
        max_image_pixels=1_000_000,
        min_image_dimension=8,
        ocr_model_cache_dir=str(tmp_path / "paddlex"),
        ocr_warmup_on_startup=False,
    )


@pytest.fixture
def fake_ocr() -> FakeOcrService:
    return FakeOcrService()


@pytest.fixture
def client(settings: Settings, fake_ocr: FakeOcrService):
    application = create_app(settings=settings, ocr_service=fake_ocr)
    with TestClient(application) as test_client:
        yield test_client
