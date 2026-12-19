"""Unit tests for PaddleOCR result normalisation and settings."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.ocr_service import (
    OcrLine,
    _extract_payload,
    build_full_text,
    drop_duplicate_lines,
    extract_lines,
    order_lines,
)


class FakeResult:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    @property
    def json(self):
        return self._payload


def test_extract_payload_reads_result_json():
    payload = {"rec_texts": ["hello"], "rec_scores": [0.9]}

    assert _extract_payload(FakeResult(payload)) == payload


def test_extract_payload_unwraps_res_key():
    payload = {"res": {"rec_texts": ["hello"], "rec_scores": [0.9]}}

    assert _extract_payload(payload) == payload["res"]


def test_extract_lines_uses_polygons_and_clamps_coordinates():
    payload = {
        "rec_texts": ["  FINAL SCORE  ", "2 - 1"],
        "rec_scores": np.array([0.98, 0.87], dtype=np.float32),
        "rec_polys": [
            np.array([[-5, 10], [105, 10], [105, 50], [5, 50]], dtype=np.float32),
            np.array([[10, 60], [90, 60], [90, 80], [10, 80]], dtype=np.float32),
        ],
    }

    lines = extract_lines(payload, width=100, height=100)

    assert [line.text for line in lines] == ["FINAL SCORE", "2 - 1"]
    assert lines[0].confidence == pytest.approx(0.98, abs=1e-6)
    assert lines[0].points[0] == (0, 10)
    assert lines[0].points[1] == (100, 10)
    assert lines[1].points == [(10, 60), (90, 60), (90, 80), (10, 80)]


def test_extract_lines_falls_back_to_rec_boxes():
    payload = {
        "rec_texts": ["box only"],
        "rec_scores": [0.75],
        "rec_boxes": np.array([[5, 6, 55, 26]], dtype=np.float32),
    }

    lines = extract_lines(payload, width=100, height=100)

    assert len(lines) == 1
    assert lines[0].points == [(5, 6), (55, 6), (55, 26), (5, 26)]


def test_extract_lines_filters_low_confidence_and_empty_text():
    payload = {
        "rec_texts": ["keep", "", "drop"],
        "rec_scores": [0.9, 0.99, 0.1],
        "rec_polys": [
            np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
            np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
            np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
        ],
    }

    lines = extract_lines(payload, width=100, height=100, min_confidence=0.5)

    assert [line.text for line in lines] == ["keep"]


def test_extract_lines_handles_empty_payload():
    assert extract_lines({}, width=10, height=10) == []


def test_extract_lines_skips_lines_without_geometry():
    payload = {"rec_texts": ["no box"], "rec_scores": [0.9]}

    assert extract_lines(payload, width=10, height=10) == []


def test_settings_env_overrides(monkeypatch):
    monkeypatch.setenv("OCR_LANG", "fr")
    monkeypatch.setenv("MAX_UPLOAD_MB", "7")
    monkeypatch.setenv("OCR_USE_TEXTLINE_ORIENTATION", "true")

    settings = Settings(_env_file=None)

    assert settings.ocr_lang == "fr"
    assert settings.max_upload_bytes == 7 * 1024 * 1024
    assert settings.ocr_use_textline_orientation is True


def test_settings_rejects_invalid_log_level(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "verbose")

    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_empty_optional_model_names_become_none(monkeypatch):
    monkeypatch.setenv("OCR_TEXT_DETECTION_MODEL_NAME", "")

    settings = Settings(_env_file=None)

    assert settings.ocr_text_detection_model_name is None


def _line(text: str, x1: int, y1: int, x2: int, y2: int, confidence: float) -> OcrLine:
    return OcrLine(
        text=text,
        confidence=confidence,
        points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
    )


def test_order_lines_sorts_top_to_bottom_then_left_to_right():
    lines = [
        _line("Rivals", 300, 60, 380, 90, 0.9),
        _line("StakeArena", 20, 60, 200, 90, 0.9),
        _line("FINAL SCORE", 20, 10, 200, 40, 0.9),
    ]

    assert [line.text for line in order_lines(lines)] == [
        "FINAL SCORE",
        "StakeArena",
        "Rivals",
    ]


def test_build_full_text_joins_same_row_fragments():
    lines = [
        _line("1", 150, 60, 170, 80, 0.9),
        _line("FINAL SCORE", 20, 10, 200, 40, 0.9),
        _line("-", 130, 62, 140, 78, 0.8),
        _line("2", 100, 60, 120, 80, 0.9),
    ]

    assert build_full_text(lines) == "FINAL SCORE\n2 - 1"


def test_drop_duplicate_lines_keeps_most_confident_box():
    lines = [
        _line("FINAL SCORE", 0, 1, 100, 20, 0.7),
        _line("FINAL SCORE", 0, 0, 100, 20, 0.9),
        _line("Possession 58%", 0, 40, 100, 60, 0.8),
    ]

    kept = drop_duplicate_lines(lines)

    assert [line.confidence for line in kept] == [0.9, 0.8]


def test_settings_confidence_defaults_and_detection_tuning():
    settings = Settings(_env_file=None)

    assert settings.ocr_min_confidence == 0.5
    assert settings.ocr_text_rec_score_thresh == 0.5
    assert settings.ocr_text_det_limit_side_len is None
    assert settings.ocr_text_det_limit_type is None
    assert settings.ocr_text_det_thresh is None
    assert settings.ocr_text_det_box_thresh is None
    assert settings.ocr_text_det_unclip_ratio is None


def test_settings_rejects_invalid_detection_limit_type():
    with pytest.raises(ValueError):
        Settings(_env_file=None, ocr_text_det_limit_type="average")


def test_blank_detection_tuning_env_values_are_none(monkeypatch):
    for name in (
        "OCR_TEXT_DET_LIMIT_SIDE_LEN",
        "OCR_TEXT_DET_LIMIT_TYPE",
        "OCR_TEXT_DET_THRESH",
        "OCR_TEXT_DET_BOX_THRESH",
        "OCR_TEXT_DET_UNCLIP_RATIO",
    ):
        monkeypatch.setenv(name, "")

    settings = Settings(_env_file=None)

    assert settings.ocr_text_det_limit_side_len is None
    assert settings.ocr_text_det_limit_type is None
    assert settings.ocr_text_det_thresh is None
    assert settings.ocr_text_det_box_thresh is None
    assert settings.ocr_text_det_unclip_ratio is None
