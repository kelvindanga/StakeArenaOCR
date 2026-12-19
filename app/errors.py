"""Domain exceptions that map cleanly onto HTTP error responses."""

from __future__ import annotations


class AppError(Exception):
    """Base class for expected, client-visible errors."""

    status_code: int = 500
    code: str = "internal_error"
    default_message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.message = message or self.default_message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.headers = headers
        super().__init__(self.message)


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"
    default_message = "Only PNG, JPG and JPEG images are supported."


class InvalidImageError(AppError):
    status_code = 400
    code = "invalid_image"
    default_message = "The uploaded file is not a valid image."


class ImageTooLargeError(AppError):
    status_code = 413
    code = "image_too_large"
    default_message = "The uploaded image exceeds the configured size limit."


class OcrNotReadyError(AppError):
    status_code = 503
    code = "ocr_not_ready"
    default_message = "The OCR engine is not ready yet."


class OcrProcessingError(AppError):
    status_code = 500
    code = "ocr_processing_failed"
    default_message = "The OCR engine failed to process the image."
