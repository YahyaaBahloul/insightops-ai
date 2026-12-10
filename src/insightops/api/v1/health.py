"""Liveness, readiness, and Apple Silicon system diagnostics endpoints."""

import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal, cast

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.config import AppEnvironment, Settings
from insightops.core.system import SystemDiagnosticsReport, evaluate_system_diagnostics
from insightops.persistence.database import DatabaseManager

ReadinessProbe = Callable[[], Awaitable[tuple[bool, str]]]

router = APIRouter(tags=["health"])


class LivenessResponse(BaseModel):
    """Response payload for process liveness probes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["alive"] = "alive"
    app_name: str
    version: str
    environment: AppEnvironment
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ComponentCheck(BaseModel):
    """Individual subsystem readiness probe outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    healthy: bool
    latency_ms: float
    detail: str


class ReadinessResponse(BaseModel):
    """Aggregated readiness probe payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ready", "not_ready"]
    checks: dict[str, ComponentCheck]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ReadinessRegistry:
    """Extensible registry of async readiness probes for runtime dependencies."""

    def __init__(self) -> None:
        self._probes: dict[str, ReadinessProbe] = {}

    def register(self, name: str, probe: ReadinessProbe) -> None:
        """Register or replace a named async readiness probe."""
        self._probes[name] = probe

    async def evaluate(self) -> tuple[bool, dict[str, ComponentCheck]]:
        """Execute all registered probes and aggregate overall readiness."""
        checks: dict[str, ComponentCheck] = {}
        for name, probe in self._probes.items():
            started = time.perf_counter()
            try:
                healthy, detail = await probe()
            except Exception as exc:  # pragma: no cover - defensive guard
                healthy = False
                detail = f"Probe error ({type(exc).__name__}): {exc}"
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            checks[name] = ComponentCheck(
                healthy=healthy,
                latency_ms=latency_ms,
                detail=detail,
            )
        all_healthy = all(check.healthy for check in checks.values())
        return all_healthy, checks


async def check_qdrant_health(
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> tuple[bool, str]:
    """Query Qdrant's HTTP /readyz endpoint with a bounded timeout."""
    url = f"{settings.qdrant_url.rstrip('/')}/readyz"
    headers: dict[str, str] = {}
    if settings.qdrant_api_key is not None:
        headers["api-key"] = settings.qdrant_api_key.get_secret_value()

    timeout = settings.readiness_probe_timeout_seconds
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned_client:
                response = await owned_client.get(url, headers=headers)
        else:
            response = await client.get(url, headers=headers, timeout=timeout)
    except (httpx.HTTPError, OSError, TimeoutError) as exc:
        return False, f"Qdrant unavailable ({type(exc).__name__}): {exc}"

    if response.status_code == 200:
        return True, f"Qdrant readiness healthy (HTTP 200 at {url})"
    return False, f"Qdrant returned HTTP {response.status_code} at {url}"


def create_default_readiness_registry(
    settings: Settings,
    db_manager: DatabaseManager | None = None,
) -> ReadinessRegistry:
    """Create the default readiness registry with application and infrastructure probes."""
    registry = ReadinessRegistry()

    async def _check_config() -> tuple[bool, str]:
        return True, f"Loaded settings for environment '{settings.app_env.value}'"

    async def _check_system_memory() -> tuple[bool, str]:
        report = evaluate_system_diagnostics(settings)
        return (
            True,
            f"status={report.pressure_status.value}, "
            f"available_mib={report.snapshot.available_memory_mib}",
        )

    async def _check_qdrant() -> tuple[bool, str]:
        return await check_qdrant_health(settings)

    registry.register("config", _check_config)
    registry.register("system_memory", _check_system_memory)
    if db_manager is not None:

        async def _check_postgres() -> tuple[bool, str]:
            return await db_manager.check_health(settings.readiness_probe_timeout_seconds)

        registry.register("postgres", _check_postgres)
    registry.register("qdrant", _check_qdrant)
    return registry


def _get_settings_from_request(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _get_registry_from_request(request: Request) -> ReadinessRegistry:
    return cast(ReadinessRegistry, request.app.state.readiness_registry)


@router.get("/health/live", response_model=LivenessResponse)
async def get_liveness(request: Request) -> LivenessResponse:
    """Return process liveness metadata."""
    settings = _get_settings_from_request(request)
    return LivenessResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
async def get_readiness(request: Request) -> ReadinessResponse | JSONResponse:
    """Evaluate all registered readiness probes and return 200 or 503."""
    registry = _get_registry_from_request(request)
    all_healthy, checks = await registry.evaluate()
    payload = ReadinessResponse(
        status="ready" if all_healthy else "not_ready",
        checks=checks,
    )
    if not all_healthy:
        return JSONResponse(status_code=503, content=payload.model_dump(mode="json"))
    return payload


@router.get("/system/diagnostics", response_model=SystemDiagnosticsReport)
async def get_system_diagnostics(request: Request) -> SystemDiagnosticsReport:
    """Return live Apple Silicon host architecture, RAM, and swap diagnostics."""
    settings = _get_settings_from_request(request)
    return evaluate_system_diagnostics(settings)
