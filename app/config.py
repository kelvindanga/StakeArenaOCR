"""Application settings loaded from environment variables / .env files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Every field can be overridden with an environment variable of the same
    (case-insensitive) name, e.g. ``OCR_LANG=fr`` or ``MAX_UPLOAD_MB=25``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application -----------------------------------------------------------
    app_name: str = "StakeArena eFootball OCR"
    app_version: str = "0.1.0"
    app_env: str = "production"
    log_level: str = "INFO"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    # Upload / image validation --------------------------------------------
    max_upload_mb: int = Field(default=15, ge=1, le=100)
    max_image_pixels: int = Field(default=40_000_000, ge=1_000_000)
    min_image_dimension: int = Field(default=16, ge=1)

    # OCR engine ------------------------------------------------------------
    ocr_lang: str = "en"
    ocr_device: str = "cpu"
    ocr_use_doc_orientation_classify: bool = False
    ocr_use_doc_unwarping: bool = False
    ocr_use_textline_orientation: bool = False
    ocr_text_detection_model_name: str | None = None
    ocr_text_recognition_model_name: str | None = None
    ocr_text_rec_score_thresh: float = Field(default=0.5, ge=0.0, le=1.0)
    ocr_min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    # Detection tuning. None means "use the PaddleX OCR pipeline defaults"
    # (limit_type=min/limit_side_len=64, thresh=0.3, box_thresh=0.6,
    # unclip_ratio=1.5). Override after measuring on real screenshots.
    ocr_text_det_limit_side_len: int | None = Field(default=None, ge=64)
    ocr_text_det_limit_type: Literal["max", "min"] | None = None
    ocr_text_det_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    ocr_text_det_box_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    ocr_text_det_unclip_ratio: float | None = Field(default=None, ge=1.0, le=4.0)
    ocr_cpu_threads: int = Field(default=0, ge=0, le=128)
    # PaddlePaddle 3.3.1's oneDNN/MKLDNN path can fail on some PP-OCR models
    # with "ConvertPirAttribute2RuntimeAttribute not support". Disabling it is
    # the safe CPU default; enable it explicitly after validating a new Paddle
    # build.
    ocr_enable_mkldnn: bool = False
    ocr_warmup_on_startup: bool = True
    ocr_model_cache_dir: str = str(Path.home() / ".paddlex")

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if level not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return level

    @field_validator(
        "ocr_text_detection_model_name",
        "ocr_text_recognition_model_name",
        "ocr_text_det_limit_side_len",
        "ocr_text_det_limit_type",
        "ocr_text_det_thresh",
        "ocr_text_det_box_thresh",
        "ocr_text_det_unclip_ratio",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
