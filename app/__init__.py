"""eFootball OCR microservice."""

from app.config import Settings, get_settings
from app.ocr_service import PaddleOcrService

__all__ = ["PaddleOcrService", "Settings", "get_settings"]
