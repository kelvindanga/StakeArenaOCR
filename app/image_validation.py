"""Upload validation and image decoding."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import cv2
import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings
from app.errors import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedMediaTypeError,
)

logger = logging.getLogger(__name__)

_ALLOWED_CONTENT_TYPES = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    # Some HTTP clients send this for binary uploads. The actual bytes are
    # still validated below and must decode as PNG or JPEG.
    "application/octet-stream": None,
}

_CHUNK_SIZE = 1024 * 1024


@dataclass(slots=True)
class ValidatedImage:
    """A validated upload, decoded to BGR (the layout PaddleOCR expects)."""

    bgr: np.ndarray
    width: int
    height: int
    format: str
    source_mode: str
    content_type: str
    size_bytes: int


def _normalise_content_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ImageTooLargeError(
                f"Image exceeds the {max_bytes // (1024 * 1024)} MB upload limit."
            )
        chunks.append(chunk)

    if total == 0:
        raise InvalidImageError("The uploaded file is empty.")
    return b"".join(chunks)


def _decode_with_pillow(
    raw: bytes,
    *,
    declared_format: str | None,
    settings: Settings,
) -> tuple[np.ndarray, str, str]:
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            detected_format = probe.format
            width, height = probe.size
            source_mode = probe.mode
            probe.verify()
    except UnidentifiedImageError as exc:
        raise InvalidImageError(
            "File content is not a recognised PNG or JPEG image."
        ) from exc
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            "Image dimensions exceed the allowed decompression limit."
        ) from exc
    except (OSError, ValueError) as exc:
        raise InvalidImageError("The image is corrupt or could not be read.") from exc

    if detected_format not in {"PNG", "JPEG"}:
        raise InvalidImageError(
            f"Detected image format {detected_format!r} is not supported."
        )

    if declared_format and detected_format != declared_format:
        raise InvalidImageError(
            f"Declared content type does not match the file content "
            f"({declared_format} vs {detected_format})."
        )

    if width < settings.min_image_dimension or height < settings.min_image_dimension:
        raise InvalidImageError(
            f"Image must be at least {settings.min_image_dimension}x"
            f"{settings.min_image_dimension} pixels."
        )

    if width * height > settings.max_image_pixels:
        raise ImageTooLargeError(
            f"Image has {width * height} pixels; the limit is "
            f"{settings.max_image_pixels}."
        )

    try:
        # Re-open: verify() leaves the file object unusable for decoding.
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if image.size != (width, height):
                raise InvalidImageError(
                    "Image dimensions changed unexpectedly during decoding."
                )
            bgr = _to_bgr(image)
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            "Image dimensions exceed the allowed decompression limit."
        ) from exc
    except InvalidImageError:
        raise
    except (OSError, ValueError) as exc:
        raise InvalidImageError("The image is corrupt or could not be decoded.") from exc

    return bgr, detected_format, source_mode


def _to_bgr(image: Image.Image) -> np.ndarray:
    # Apply EXIF orientation so boxes match what a human sees.
    image = ImageOps.exif_transpose(image)

    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        image = image.convert("RGB")

    rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


async def validate_upload(upload: UploadFile, settings: Settings) -> ValidatedImage:
    """Read, size-check and decode an uploaded PNG/JPEG image."""

    content_type = _normalise_content_type(upload.content_type)
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"Unsupported content type {content_type or 'unknown'!r}. "
            "Allowed types: image/png, image/jpeg, image/jpg."
        )

    declared_format = _ALLOWED_CONTENT_TYPES[content_type]
    raw = await _read_limited(upload, settings.max_upload_bytes)

    bgr, detected_format, source_mode = _decode_with_pillow(
        raw, declared_format=declared_format, settings=settings
    )

    height, width = bgr.shape[:2]
    logger.info(
        "upload validated",
        extra={
            "image_width": width,
            "image_height": height,
            "image_format": detected_format,
            "image_mode": source_mode,
            "size_bytes": len(raw),
        },
    )

    return ValidatedImage(
        bgr=bgr,
        width=width,
        height=height,
        format=detected_format,
        source_mode=source_mode,
        content_type=content_type,
        size_bytes=len(raw),
    )
