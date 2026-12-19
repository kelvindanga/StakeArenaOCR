"""Tests for the reusable PaddleOCR service wrapper (engine mocked)."""

from __future__ import annotations

import importlib.metadata
import sys
import types

import numpy as np
import pytest

from app.config import Settings
from app.errors import OcrProcessingError
from app.ocr_service import PaddleOcrService


class FakeResult:
    def __init__(self) -> None:
        self.json = {
            "rec_texts": ["FINAL SCORE", ""],
            "rec_scores": np.array([0.97, 0.5], dtype=np.float32),
            "rec_polys": np.array(
                [
                    [[10, 10], [200, 10], [200, 40], [10, 40]],
                    [[0, 0], [10, 0], [10, 10], [0, 10]],
                ],
                dtype=np.float32,
            ),
        }


class FakePaddleOCR:
    instances: list["FakePaddleOCR"] = []
    fail = False

    def __init__(self, **kwargs) -> None:
        if FakePaddleOCR.fail:
            raise RuntimeError("model download failed")
        self.kwargs = kwargs
        self.predict_calls = 0
        FakePaddleOCR.instances.append(self)

    def predict(self, image):
        self.predict_calls += 1
        return [FakeResult()]


@pytest.fixture
def fake_paddle(monkeypatch):
    FakePaddleOCR.instances.clear()
    FakePaddleOCR.fail = False
    module = types.SimpleNamespace(PaddleOCR=FakePaddleOCR)
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.8.0")
    return FakePaddleOCR


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "log_level": "WARNING",
        "ocr_model_cache_dir": str(tmp_path / "paddlex"),
        "ocr_warmup_on_startup": True,
    }
    values.update(overrides)
    return Settings(**values)


def test_initialize_builds_paddleocr_with_supported_parameters(tmp_path, fake_paddle):
    service = PaddleOcrService(
        _settings(
            tmp_path,
            ocr_lang="en",
            ocr_device="cpu",
            ocr_text_detection_model_name="PP-OCRv5_mobile_det",
            ocr_text_recognition_model_name="PP-OCRv5_mobile_rec",
            ocr_text_rec_score_thresh=0.4,
            ocr_cpu_threads=1,
        )
    )

    service.initialize()
    service.initialize()  # idempotent

    assert service.ready is True
    assert service.version == "3.8.0"
    assert len(fake_paddle.instances) == 1
    kwargs = fake_paddle.instances[0].kwargs
    assert kwargs["lang"] == "en"
    assert kwargs["device"] == "cpu"
    assert kwargs["use_doc_orientation_classify"] is False
    assert kwargs["use_doc_unwarping"] is False
    assert kwargs["use_textline_orientation"] is False
    assert kwargs["text_detection_model_name"] == "PP-OCRv5_mobile_det"
    assert kwargs["text_recognition_model_name"] == "PP-OCRv5_mobile_rec"
    assert kwargs["text_rec_score_thresh"] == 0.4
    assert kwargs["enable_mkldnn"] is False
    # Warm-up plus no explicit scan yet.
    assert fake_paddle.instances[0].predict_calls == 1


def test_initialize_can_enable_mkldnn(tmp_path, fake_paddle):
    service = PaddleOcrService(
        _settings(tmp_path, ocr_enable_mkldnn=True, ocr_warmup_on_startup=False)
    )

    service.initialize()

    assert fake_paddle.instances[0].kwargs["enable_mkldnn"] is True


def test_initialize_passes_detection_tuning_only_when_set(tmp_path, fake_paddle):
    service = PaddleOcrService(
        _settings(
            tmp_path,
            ocr_text_det_limit_side_len=960,
            ocr_text_det_limit_type="max",
            ocr_text_det_thresh=0.25,
            ocr_text_det_box_thresh=0.5,
            ocr_text_det_unclip_ratio=1.8,
            ocr_warmup_on_startup=False,
        )
    )

    service.initialize()

    kwargs = fake_paddle.instances[0].kwargs
    assert kwargs["text_det_limit_side_len"] == 960
    assert kwargs["text_det_limit_type"] == "max"
    assert kwargs["text_det_thresh"] == 0.25
    assert kwargs["text_det_box_thresh"] == 0.5
    assert kwargs["text_det_unclip_ratio"] == 1.8


def test_initialize_omits_unset_detection_tuning(tmp_path, fake_paddle):
    service = PaddleOcrService(_settings(tmp_path, ocr_warmup_on_startup=False))

    service.initialize()

    kwargs = fake_paddle.instances[0].kwargs
    for key in (
        "text_det_limit_side_len",
        "text_det_limit_type",
        "text_det_thresh",
        "text_det_box_thresh",
        "text_det_unclip_ratio",
    ):
        assert key not in kwargs


def test_initialize_fails_fast_when_engine_cannot_start(tmp_path, fake_paddle):
    fake_paddle.fail = True
    service = PaddleOcrService(_settings(tmp_path))

    with pytest.raises(OcrProcessingError):
        service.initialize()

    assert service.ready is False


def test_scan_requires_initialisation(tmp_path, fake_paddle):
    service = PaddleOcrService(_settings(tmp_path, ocr_warmup_on_startup=False))

    with pytest.raises(OcrProcessingError):
        service.scan(np.zeros((10, 10, 3), dtype=np.uint8), width=10, height=10)


def test_scan_returns_lines_and_updates_stats(tmp_path, fake_paddle):
    service = PaddleOcrService(_settings(tmp_path, ocr_warmup_on_startup=False))
    service.initialize()

    lines = service.scan(np.zeros((50, 300, 3), dtype=np.uint8), width=300, height=50)

    assert [line.text for line in lines] == ["FINAL SCORE"]
    assert lines[0].confidence == pytest.approx(0.97)
    assert service.total_scans == 1
    assert service.last_processing_time_ms is not None
    assert service.status()["ready"] is True
    assert service.status()["model_cache_dir"].endswith("paddlex")


def test_scan_wraps_engine_errors(tmp_path, fake_paddle, monkeypatch):
    service = PaddleOcrService(_settings(tmp_path, ocr_warmup_on_startup=False))
    service.initialize()
    monkeypatch.setattr(
        fake_paddle.instances[0],
        "predict",
        lambda image: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(OcrProcessingError):
        service.scan(np.zeros((10, 10, 3), dtype=np.uint8), width=10, height=10)

    assert service.total_scans == 1
