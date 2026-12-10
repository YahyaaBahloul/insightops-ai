"""Unit tests for structured logging and async contextvars correlation."""

import asyncio
import io
import json

from insightops.core.config import LogFormat, LogLevel
from insightops.core.logging import (
    bind_request_context,
    clear_request_context,
    configure_logging,
    get_logger,
    get_request_id,
)


def test_json_logging_includes_request_id_and_metadata() -> None:
    """JSON logging emits parseable JSON lines with bound request_id."""
    stream = io.StringIO()
    configure_logging(log_level=LogLevel.INFO, log_format=LogFormat.JSON, stream=stream)
    clear_request_context()

    bind_request_context("req-abc-123", component="unit_test")
    try:
        assert get_request_id() == "req-abc-123"
        logger = get_logger("insightops.tests")
        logger.info("sample_event", count=42)
    finally:
        clear_request_context()

    assert get_request_id() is None
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "sample_event"
    assert payload["level"] == "info"
    assert payload["request_id"] == "req-abc-123"
    assert payload["component"] == "unit_test"
    assert payload["count"] == 42
    assert "timestamp" in payload


def test_console_logging_renders_human_readable_output() -> None:
    """Console logging writes event names and structured key-value fields."""
    stream = io.StringIO()
    configure_logging(log_level=LogLevel.DEBUG, log_format=LogFormat.CONSOLE, stream=stream)
    clear_request_context()

    logger = get_logger("insightops.console")
    logger.debug("console_probe", status="ok")

    output = stream.getvalue()
    assert "console_probe" in output
    assert "status=ok" in output


def test_json_logging_serializes_exceptions() -> None:
    """Exception logging under JSON format embeds formatted traceback text."""
    stream = io.StringIO()
    configure_logging(log_level=LogLevel.ERROR, log_format=LogFormat.JSON, stream=stream)
    clear_request_context()

    logger = get_logger("insightops.exc")
    try:
        raise ValueError("boom-value")
    except ValueError:
        logger.exception("operation_failed")

    payload = json.loads(stream.getvalue().strip())
    assert payload["event"] == "operation_failed"
    assert payload["level"] == "error"
    assert "ValueError: boom-value" in payload["exception"]


async def test_async_contextvars_isolation_across_concurrent_tasks() -> None:
    """Concurrent asyncio tasks keep independent request_id values."""
    stream = io.StringIO()
    configure_logging(log_level=LogLevel.INFO, log_format=LogFormat.JSON, stream=stream)
    clear_request_context()
    logger = get_logger("insightops.async")

    async def worker(req_id: str, delay: float) -> str | None:
        bind_request_context(req_id)
        try:
            await asyncio.sleep(delay)
            observed = get_request_id()
            logger.info("worker_tick")
            return observed
        finally:
            clear_request_context()

    results = await asyncio.gather(
        worker("req-1", 0.02),
        worker("req-2", 0.01),
    )
    assert list(results) == ["req-1", "req-2"]
    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    recorded_ids = {record["request_id"] for record in records}
    assert recorded_ids == {"req-1", "req-2"}
