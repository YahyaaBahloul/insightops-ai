"""Domain exceptions and standardized FastAPI error response handlers."""

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from insightops.core.logging import get_logger, get_request_id

logger = get_logger(__name__)


class InsightOpsError(Exception):
    """Base application error carrying an API error code and HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INSIGHTOPS_ERROR",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class ConfigurationError(InsightOpsError):
    """Raised when runtime configuration invariants fail."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="CONFIGURATION_ERROR",
            status_code=500,
            details=details,
        )


class ResourceValidationError(InsightOpsError):
    """Raised when domain-level input or state validation fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="VALIDATION_ERROR",
            status_code=422,
            details=details,
        )


class ServiceUnavailableError(InsightOpsError):
    """Raised when a required subsystem or dependency is unavailable."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="SERVICE_UNAVAILABLE",
            status_code=503,
            details=details,
        )


class ErrorResponse(BaseModel):
    """Standardized JSON error payload returned by API exception handlers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | list[dict[str, Any]] | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _resolve_request_id(request: Request) -> str | None:
    """Resolve request_id from FastAPI request state or structlog contextvars."""
    state_request_id = getattr(request.state, "request_id", None)
    if isinstance(state_request_id, str):
        return state_request_id
    return get_request_id()


def _build_error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    request_id: str | None,
    details: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> JSONResponse:
    """Serialize an ErrorResponse into a JSONResponse with correlation headers."""
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        details=details,
    )
    headers = {"X-Request-ID": request_id} if request_id is not None else None
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""

    @app.exception_handler(InsightOpsError)
    async def _handle_insightops_error(
        request: Request,
        exc: InsightOpsError,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.warning(
            "domain_error",
            error_code=exc.code,
            status_code=exc.status_code,
            message=exc.message,
        )
        return _build_error_response(
            status_code=exc.status_code,
            error_code=exc.code,
            message=exc.message,
            request_id=request_id,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        sanitized_errors: list[dict[str, Any]] = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        logger.warning(
            "request_validation_error",
            error_count=len(sanitized_errors),
        )
        return _build_error_response(
            status_code=422,
            error_code="REQUEST_VALIDATION_ERROR",
            message="Request validation failed.",
            request_id=request_id,
            details=sanitized_errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        detail_message = exc.detail if isinstance(exc.detail, str) else "HTTP request failed."
        return _build_error_response(
            status_code=exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=detail_message,
            request_id=request_id,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_exception(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.exception(
            "unhandled_server_error",
            exc_info=exc,
            path=request.url.path,
        )
        return _build_error_response(
            status_code=500,
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
        )
