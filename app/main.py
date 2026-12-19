"""FastAPI application for eFootball screenshot OCR."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.errors import (
    AppError,
    OcrNotReadyError,
)
from app.image_validation import validate_upload
from app.logging_config import configure_logging, get_request_id, request_id_ctx
from app.ocr_service import (
    OcrEngine,
    OcrLine,
    PaddleOcrService,
    build_full_text,
    drop_duplicate_lines,
    order_lines,
)
from app.schemas import (
    BoundingBox,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ImageInfo,
    OcrInfo,
    OcrStatus,
    ScanResponse,
    TextLine,
)

logger = logging.getLogger(__name__)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _safe_filename(name: str | None) -> str:
    """Keep only a printable base name; never echo directory components."""

    candidate = (name or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    candidate = "".join(character for character in candidate if character.isprintable()).strip()
    return candidate[:255] or "upload"


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=get_request_id(),
        )
    )
    response = JSONResponse(
        status_code=status_code,
        content=body.model_dump(),
        headers=headers,
    )
    response.headers["X-Request-ID"] = get_request_id()
    return response


def _describe_validation_error(exc: RequestValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors()[:5]:
        location = ".".join(str(item) for item in error.get("loc", ()) if item != "body")
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "Request validation failed."


def _to_text_line(line: OcrLine) -> TextLine:
    xs = [point[0] for point in line.points]
    ys = [point[1] for point in line.points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return TextLine(
        text=line.text,
        confidence=line.confidence,
        box=BoundingBox(
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            width=x_max - x_min,
            height=y_max - y_min,
            points=line.points,
        ),
    )


def create_app(
    settings: Settings | None = None,
    ocr_service: OcrEngine | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.app_name, settings.app_version)

    service: OcrEngine = ocr_service or PaddleOcrService(settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "application starting",
            extra={
                "environment": settings.app_env,
                "version": settings.app_version,
                "ocr_engine": getattr(service, "engine_name", type(service).__name__),
            },
        )
        service.initialize()
        application.state.started_at = time.monotonic()
        logger.info("application ready", extra={"environment": settings.app_env})
        try:
            yield
        finally:
            logger.info("application shutting down")

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "OCR microservice for eFootball screenshots. Extracts text, "
            "bounding boxes and per-line confidence from PNG/JPEG uploads."
        ),
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.ocr_service = service

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "client": request.client.host if request.client else None,
                },
            )
            request_id_ctx.reset(token)

    @application.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error(
                "application error",
                extra={"error_code": exc.code, "status_code": exc.status_code},
                exc_info=exc,
            )
        else:
            logger.warning(
                "request rejected",
                extra={"error_code": exc.code, "status_code": exc.status_code},
            )
        return _error_response(
            request, exc.status_code, exc.code, exc.message, headers=exc.headers
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        message = _describe_validation_error(exc)
        logger.warning("request validation failed", extra={"detail": message})
        return _error_response(request, 422, "validation_error", message)

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = {
            404: "not_found",
            405: "method_not_allowed",
            413: "image_too_large",
            415: "unsupported_media_type",
        }.get(exc.status_code, "http_error")
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return _error_response(
            request, exc.status_code, code, detail, headers=dict(exc.headers or {})
        )

    @application.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled exception")
        return _error_response(
            request,
            500,
            "internal_error",
            "An unexpected error occurred. Please retry.",
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        tags=["system"],
        summary="Liveness and OCR readiness",
    )
    async def health(response: Response) -> HealthResponse:
        status = service.status() if hasattr(service, "status") else {
            "ready": service.ready,
            "engine": "PaddleOCR",
            "version": service.version,
            "language": settings.ocr_lang,
            "device": settings.ocr_device,
            "model_cache_dir": settings.ocr_model_cache_dir,
            "initialized_at": None,
            "total_scans": 0,
            "last_processing_time_ms": None,
        }
        ready = bool(status.get("ready"))
        if not ready:
            response.status_code = 503
        started_at = getattr(application.state, "started_at", None)
        uptime = time.monotonic() - started_at if started_at else 0.0
        return HealthResponse(
            status="ok" if ready else "degraded",
            service=settings.app_name,
            version=settings.app_version,
            environment=settings.app_env,
            uptime_seconds=round(uptime, 3),
            ocr=OcrStatus(**status),
        )

    @application.post(
        "/api/v1/scan",
        response_model=ScanResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["ocr"],
        summary="Extract text, bounding boxes and confidence from a screenshot",
    )
    async def scan(request: Request, file: UploadFile = File(...)) -> ScanResponse:
        if not service.ready:
            raise OcrNotReadyError()

        settings_local = application.state.settings
        safe_filename = _safe_filename(file.filename)

        try:
            validated = await validate_upload(file, settings_local)
        finally:
            await file.close()

        started = time.perf_counter()
        lines = await run_in_threadpool(
            service.scan,
            validated.bgr,
            width=validated.width,
            height=validated.height,
        )
        total_ms = round((time.perf_counter() - started) * 1000, 2)

        ordered_lines = order_lines(drop_duplicate_lines(lines))
        text_lines = [_to_text_line(line) for line in ordered_lines]
        average_confidence = (
            round(sum(line.confidence for line in text_lines) / len(text_lines), 6)
            if text_lines
            else None
        )

        logger.info(
            "scan completed",
            extra={
                "upload_filename": safe_filename,
                "line_count": len(text_lines),
                "total_duration_ms": total_ms,
            },
        )

        return ScanResponse(
            request_id=get_request_id(),
            filename=safe_filename,
            content_type=validated.content_type,
            image=ImageInfo(
                width=validated.width,
                height=validated.height,
                format=validated.format,
                source_mode=validated.source_mode,
                size_bytes=validated.size_bytes,
            ),
            ocr=OcrInfo(
                engine=getattr(service, "engine_name", "PaddleOCR"),
                version=service.version,
                language=settings_local.ocr_lang,
                line_count=len(text_lines),
                average_confidence=average_confidence,
                processing_time_ms=total_ms,
                full_text=build_full_text(ordered_lines),
                lines=text_lines,
            ),
        )

    return application


app = create_app()
