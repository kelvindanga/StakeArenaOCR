"""Pydantic request/response models for the OCR API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned bounds plus the original four-corner polygon."""

    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(ge=0)
    y_max: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    points: list[tuple[int, int]] = Field(
        description="Four (x, y) corner points in reading order, top-left first."
    )


class TextLine(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBox


class ImageInfo(BaseModel):
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    format: Literal["PNG", "JPEG"]
    source_mode: str = Field(description="Pillow mode of the uploaded image, e.g. RGB or RGBA.")
    size_bytes: int = Field(ge=1)


class OcrInfo(BaseModel):
    engine: str = "PaddleOCR"
    version: str
    language: str
    line_count: int = Field(ge=0)
    average_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    processing_time_ms: float = Field(ge=0.0)
    full_text: str
    lines: list[TextLine]


class ScanResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    filename: str
    content_type: str
    image: ImageInfo
    ocr: OcrInfo


class OcrStatus(BaseModel):
    ready: bool
    engine: str = "PaddleOCR"
    version: str
    language: str
    device: str
    model_cache_dir: str
    initialized_at: datetime | None = None
    total_scans: int = Field(ge=0)
    last_processing_time_ms: float | None = Field(default=None, ge=0.0)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    uptime_seconds: float = Field(ge=0.0)
    ocr: OcrStatus


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    error: ErrorDetail
