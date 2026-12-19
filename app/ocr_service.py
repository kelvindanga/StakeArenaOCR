"""Reusable, application-level PaddleOCR service.

PaddleOCR is imported lazily so the FastAPI app can be imported (and unit
tested with a fake engine) on machines where PaddlePaddle is not installed.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

import cv2
import numpy as np

from app.config import Settings
from app.errors import OcrProcessingError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OcrLine:
    text: str
    confidence: float
    points: list[tuple[int, int]]


class OcrEngine(Protocol):
    """Interface used by the HTTP layer (and by test doubles)."""

    @property
    def ready(self) -> bool: ...

    @property
    def version(self) -> str: ...

    def initialize(self) -> None: ...

    def scan(self, bgr_image: np.ndarray, *, width: int, height: int) -> list[OcrLine]: ...


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _extract_payload(result: Any) -> dict[str, Any]:
    """Normalise a PaddleOCR 3.x Result object into its result dictionary."""

    payload: Any = getattr(result, "json", None)
    if callable(payload):
        payload = payload()
    if payload is None and isinstance(result, dict):
        payload = result

    if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
        payload = payload["res"]

    return payload if isinstance(payload, dict) else {}


def extract_lines(
    payload: dict[str, Any],
    *,
    width: int,
    height: int,
    min_confidence: float = 0.0,
) -> list[OcrLine]:
    """Convert a PaddleOCR result payload into normalised text lines.

    PaddleOCR 3.x returns ``rec_texts``, ``rec_scores`` and ``rec_polys``
    (or ``rec_boxes``). The coordinates are clamped to the image bounds and
    the four-corner polygon is preserved alongside the axis-aligned box.
    """

    texts = payload.get("rec_texts")
    if texts is None:
        texts = []
    scores = payload.get("rec_scores")
    if scores is None:
        scores = []
    polys = payload.get("rec_polys")
    boxes = payload.get("rec_boxes")

    texts_list = list(texts)
    scores_list = list(scores)
    polys_list = list(polys) if polys is not None else []
    boxes_list = list(boxes) if boxes is not None else []

    lines: list[OcrLine] = []
    for index, raw_text in enumerate(texts_list):
        text = str(raw_text).strip()
        if not text:
            continue

        try:
            confidence = float(scores_list[index])
        except (IndexError, TypeError, ValueError):
            confidence = 0.0
        confidence = _clamp(confidence, 0.0, 1.0)
        if confidence < min_confidence:
            continue

        points: list[tuple[int, int]] = []
        if index < len(polys_list):
            try:
                poly = np.asarray(polys_list[index], dtype=float).reshape(-1, 2)
                points = [
                    (
                        int(round(_clamp(float(x), 0.0, float(width)))),
                        int(round(_clamp(float(y), 0.0, float(height)))),
                    )
                    for x, y in poly[:4]
                ]
            except (TypeError, ValueError):
                points = []

        if len(points) < 4 and index < len(boxes_list):
            try:
                x1, y1, x2, y2 = [float(v) for v in np.asarray(boxes_list[index]).reshape(-1)[:4]]
                x1, x2 = sorted((_clamp(x1, 0.0, float(width)), _clamp(x2, 0.0, float(width))))
                y1, y2 = sorted((_clamp(y1, 0.0, float(height)), _clamp(y2, 0.0, float(height))))
                points = [
                    (int(round(x1)), int(round(y1))),
                    (int(round(x2)), int(round(y1))),
                    (int(round(x2)), int(round(y2))),
                    (int(round(x1)), int(round(y2))),
                ]
            except (TypeError, ValueError):
                points = []

        if len(points) < 4:
            logger.debug("dropping OCR line without geometry", extra={"text_length": len(text)})
            continue

        lines.append(OcrLine(text=text, confidence=round(confidence, 6), points=points))

    return lines


def _line_bounds(line: OcrLine) -> tuple[int, int, int, int]:
    xs = [point[0] for point in line.points]
    ys = [point[1] for point in line.points]
    return min(xs), min(ys), max(xs), max(ys)


def _box_iou(first: OcrLine, second: OcrLine) -> float:
    x1, y1, x2, y2 = _line_bounds(first)
    other_x1, other_y1, other_x2, other_y2 = _line_bounds(second)
    overlap_width = max(0, min(x2, other_x2) - max(x1, other_x1))
    overlap_height = max(0, min(y2, other_y2) - max(y1, other_y1))
    overlap = overlap_width * overlap_height
    if overlap == 0:
        return 0.0

    area = max(1, x2 - x1) * max(1, y2 - y1)
    other_area = max(1, other_x2 - other_x1) * max(1, other_y2 - other_y1)
    union = area + other_area - overlap
    return overlap / union if union else 0.0


def drop_duplicate_lines(
    lines: list[OcrLine], *, iou_threshold: float = 0.9
) -> list[OcrLine]:
    """Keep the highest-confidence line from groups of near-identical boxes."""

    kept: list[OcrLine] = []
    for line in sorted(lines, key=lambda candidate: -candidate.confidence):
        if any(_box_iou(line, existing) > iou_threshold for existing in kept):
            continue
        kept.append(line)
    return kept


def _group_rows(
    lines: list[OcrLine], *, row_overlap: float = 0.6
) -> list[list[OcrLine]]:
    """Group lines into visual rows using their vertical centres and heights."""

    annotated: list[tuple[OcrLine, int, float, int]] = []
    for line in lines:
        x1, y1, x2, y2 = _line_bounds(line)
        annotated.append((line, x1, (y1 + y2) / 2, max(1, y2 - y1)))
    annotated.sort(key=lambda item: (item[2], item[1]))

    rows: list[list[tuple[OcrLine, int, float, int]]] = []
    for item in annotated:
        if not rows:
            rows.append([item])
            continue

        current = rows[-1]
        row_centre = sum(entry[2] for entry in current) / len(current)
        row_height = max(entry[3] for entry in current)
        tolerance = row_overlap * max(row_height, item[3])
        if abs(item[2] - row_centre) <= tolerance:
            current.append(item)
        else:
            rows.append([item])

    return [
        [entry[0] for entry in sorted(row, key=lambda item: item[1])] for row in rows
    ]


def order_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """Return lines in top-to-bottom, left-to-right reading order."""

    return [line for row in _group_rows(lines) for line in row]


def build_full_text(lines: list[OcrLine]) -> str:
    """Join same-row fragments with spaces and rows with newlines."""

    return "\n".join(
        " ".join(line.text for line in row) for row in _group_rows(lines)
    )


class PaddleOcrService:
    """Thread-safe wrapper around a single PaddleOCR pipeline instance."""

    engine_name = "PaddleOCR"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ocr: Any | None = None
        self._version = "unknown"
        self._ready = False
        self._init_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._initialized_at: datetime | None = None
        self._total_scans = 0
        self._last_processing_time_ms: float | None = None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def version(self) -> str:
        return self._version

    @property
    def initialized_at(self) -> datetime | None:
        return self._initialized_at

    @property
    def total_scans(self) -> int:
        return self._total_scans

    @property
    def last_processing_time_ms(self) -> float | None:
        return self._last_processing_time_ms

    def initialize(self) -> None:
        """Download/load models and run a warm-up inference. Idempotent."""

        with self._init_lock:
            if self._ready:
                return

            cache_dir = self._settings.ocr_model_cache_dir
            os.environ.setdefault("PADDLE_PDX_CACHE_HOME", cache_dir)
            os.makedirs(cache_dir, exist_ok=True)

            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise OcrProcessingError(
                    "PaddleOCR is not installed; install requirements.txt first."
                ) from exc

            try:
                self._version = importlib.metadata.version("paddleocr")
            except importlib.metadata.PackageNotFoundError:  # pragma: no cover
                self._version = "unknown"

            kwargs: dict[str, Any] = {
                "lang": self._settings.ocr_lang,
                "device": self._settings.ocr_device,
                "use_doc_orientation_classify": self._settings.ocr_use_doc_orientation_classify,
                "use_doc_unwarping": self._settings.ocr_use_doc_unwarping,
                "use_textline_orientation": self._settings.ocr_use_textline_orientation,
                "text_rec_score_thresh": self._settings.ocr_text_rec_score_thresh,
                "enable_mkldnn": self._settings.ocr_enable_mkldnn,
            }
            if self._settings.ocr_text_detection_model_name:
                kwargs["text_detection_model_name"] = (
                    self._settings.ocr_text_detection_model_name
                )
            if self._settings.ocr_text_recognition_model_name:
                kwargs["text_recognition_model_name"] = (
                    self._settings.ocr_text_recognition_model_name
                )

            det_tuning = {
                "text_det_limit_side_len": self._settings.ocr_text_det_limit_side_len,
                "text_det_limit_type": self._settings.ocr_text_det_limit_type,
                "text_det_thresh": self._settings.ocr_text_det_thresh,
                "text_det_box_thresh": self._settings.ocr_text_det_box_thresh,
                "text_det_unclip_ratio": self._settings.ocr_text_det_unclip_ratio,
            }
            kwargs.update({key: value for key, value in det_tuning.items() if value is not None})

            if self._settings.ocr_cpu_threads > 0:
                try:
                    import paddle

                    paddle.set_num_threads(self._settings.ocr_cpu_threads)
                    logger.info(
                        "paddle cpu threads configured",
                        extra={"cpu_threads": self._settings.ocr_cpu_threads},
                    )
                except Exception:  # pragma: no cover - best effort tuning
                    logger.warning("could not configure paddle cpu threads", exc_info=True)

            logger.info(
                "initialising OCR engine",
                extra={
                    "engine": self.engine_name,
                    "version": self._version,
                    "language": self._settings.ocr_lang,
                    "device": self._settings.ocr_device,
                    "model_cache_dir": cache_dir,
                    "parameters": sorted(kwargs),
                },
            )
            started = time.perf_counter()

            try:
                self._ocr = PaddleOCR(**kwargs)
                if self._settings.ocr_warmup_on_startup:
                    self._warmup()
            except Exception as exc:
                self._ocr = None
                logger.exception("OCR engine initialisation failed")
                raise OcrProcessingError(
                    "OCR engine initialisation failed. Check the container logs "
                    "and model download connectivity."
                ) from exc

            self._ready = True
            self._initialized_at = datetime.now(timezone.utc)
            logger.info(
                "OCR engine ready",
                extra={
                    "engine": self.engine_name,
                    "version": self._version,
                    "startup_time_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )

    def _warmup(self) -> None:
        """Run one inference so models are downloaded and kernels initialised."""

        assert self._ocr is not None
        image = np.full((160, 640, 3), 255, dtype=np.uint8)
        cv2.putText(
            image,
            "StakeArena OCR 2026",
            (24, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        started = time.perf_counter()
        results = self._ocr.predict(image)
        lines = extract_lines(
            _extract_payload(results[0]) if results else {},
            width=image.shape[1],
            height=image.shape[0],
            min_confidence=0.0,
        )
        logger.info(
            "OCR warm-up complete",
            extra={
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "lines_detected": len(lines),
            },
        )

    def scan(self, bgr_image: np.ndarray, *, width: int, height: int) -> list[OcrLine]:
        if not self._ready or self._ocr is None:
            raise OcrProcessingError("OCR engine is not initialised.")

        started = time.perf_counter()
        try:
            # Paddle's predictor is not safe for concurrent inference on one
            # instance; serialise requests. FastAPI still serves /health while
            # an inference is in progress.
            with self._inference_lock:
                results = self._ocr.predict(bgr_image)
        except Exception as exc:
            self._total_scans += 1
            logger.exception("OCR inference failed")
            raise OcrProcessingError() from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        lines: list[OcrLine] = []
        for result in results or []:
            lines.extend(
                extract_lines(
                    _extract_payload(result),
                    width=width,
                    height=height,
                    min_confidence=self._settings.ocr_min_confidence,
                )
            )

        with self._init_lock:
            self._total_scans += 1
            self._last_processing_time_ms = round(elapsed_ms, 2)

        logger.info(
            "OCR inference complete",
            extra={
                "duration_ms": round(elapsed_ms, 2),
                "lines_detected": len(lines),
                "image_width": width,
                "image_height": height,
            },
        )
        return lines

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "engine": self.engine_name,
            "version": self._version,
            "language": self._settings.ocr_lang,
            "device": self._settings.ocr_device,
            "model_cache_dir": os.environ.get(
                "PADDLE_PDX_CACHE_HOME", self._settings.ocr_model_cache_dir
            ),
            "initialized_at": self._initialized_at,
            "total_scans": self._total_scans,
            "last_processing_time_ms": self._last_processing_time_ms,
        }
