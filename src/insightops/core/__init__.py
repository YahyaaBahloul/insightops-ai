"""Core configuration, logging, error handling, and system diagnostics."""

from insightops.core.config import AppEnvironment, LogFormat, LogLevel, Settings, get_settings
from insightops.core.errors import (
    ConfigurationError,
    ErrorResponse,
    InsightOpsError,
    ResourceValidationError,
    ServiceUnavailableError,
    register_exception_handlers,
)
from insightops.core.logging import (
    bind_request_context,
    clear_request_context,
    configure_logging,
    get_logger,
    get_request_id,
)
from insightops.core.system import (
    MemoryPressureStatus,
    RawMemorySnapshot,
    SystemDiagnosticsReport,
    collect_raw_memory_snapshot,
    evaluate_system_diagnostics,
)

__all__ = [
    "AppEnvironment",
    "ConfigurationError",
    "ErrorResponse",
    "InsightOpsError",
    "LogFormat",
    "LogLevel",
    "MemoryPressureStatus",
    "RawMemorySnapshot",
    "ResourceValidationError",
    "ServiceUnavailableError",
    "Settings",
    "SystemDiagnosticsReport",
    "bind_request_context",
    "clear_request_context",
    "collect_raw_memory_snapshot",
    "configure_logging",
    "evaluate_system_diagnostics",
    "get_logger",
    "get_request_id",
    "get_settings",
    "register_exception_handlers",
]
