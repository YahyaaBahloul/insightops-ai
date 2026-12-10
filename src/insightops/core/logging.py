"""Structured logging configuration with async request_id propagation."""

import logging
import sys
from typing import Any, TextIO, cast

import structlog

from insightops.core.config import LogFormat, LogLevel


def bind_request_context(request_id: str, **kwargs: Any) -> None:
    """Bind request-scoped correlation fields into structlog contextvars."""
    structlog.contextvars.bind_contextvars(request_id=request_id, **kwargs)


def clear_request_context() -> None:
    """Clear all request-scoped structlog contextvars."""
    structlog.contextvars.clear_contextvars()


def get_request_id() -> str | None:
    """Return the active correlation request_id from contextvars, if bound."""
    context = structlog.contextvars.get_contextvars()
    value = context.get("request_id")
    return value if isinstance(value, str) else None


def configure_logging(
    log_level: LogLevel = LogLevel.INFO,
    log_format: LogFormat = LogFormat.CONSOLE,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and stdlib logging with deterministic formatting."""
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]

    renderer: structlog.types.Processor
    if log_format == LogFormat.JSON:
        shared_processors.append(structlog.processors.format_exc_info)
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=False)

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    target_stream = stream if stream is not None else sys.stdout
    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level.value)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a typed structlog bound logger."""
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))
