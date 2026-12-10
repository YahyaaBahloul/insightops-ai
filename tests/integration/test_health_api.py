"""Integration tests for FastAPI health, diagnostics, middleware, and error envelopes."""

import httpx
import pytest
from fastapi import Query
from fastapi.testclient import TestClient
from pydantic import SecretStr

from insightops.core.config import AppEnvironment, LogFormat, Settings
from insightops.core.errors import (
    ConfigurationError,
    ResourceValidationError,
    ServiceUnavailableError,
)
from insightops.main import create_app


def _make_test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env=AppEnvironment.TEST,
        log_format=LogFormat.JSON,
    )


def test_lifespan_startup_and_shutdown() -> None:
    """TestClient context triggers FastAPI lifespan startup and shutdown hooks."""
    app = create_app(_make_test_settings())
    with TestClient(app) as client:
        response = client.get("/api/v1/health/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"


async def test_liveness_and_request_id_propagation() -> None:
    """Liveness returns metadata and generates or echoes X-Request-ID."""
    app = create_app(_make_test_settings())
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            generated_resp = await client.get("/api/v1/health/live")
            assert generated_resp.status_code == 200
            generated_id = generated_resp.headers.get("X-Request-ID")
            assert generated_id is not None and len(generated_id) > 0
            assert generated_resp.json()["environment"] == "test"

            echoed_resp = await client.get(
                "/api/v1/health/live",
                headers={"X-Request-ID": "trace-custom-42"},
            )
            assert echoed_resp.status_code == 200
            assert echoed_resp.headers["X-Request-ID"] == "trace-custom-42"

            blank_header_resp = await client.get(
                "/api/v1/health/live",
                headers={"X-Request-ID": "   "},
            )
            assert blank_header_resp.status_code == 200
            assert blank_header_resp.headers["X-Request-ID"].strip() != ""
    finally:
        await app.state.db_manager.dispose()


@pytest.mark.integration
async def test_readiness_healthy_and_degraded_states(integration_settings: Settings) -> None:
    """Readiness returns 200 with live Postgres/Qdrant and 503 when any probe fails."""
    app = create_app(integration_settings)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            healthy_resp = await client.get("/api/v1/health/ready")
            assert healthy_resp.status_code == 200
            healthy_body = healthy_resp.json()
            assert healthy_body["status"] == "ready"
            assert healthy_body["checks"]["config"]["healthy"] is True
            assert healthy_body["checks"]["system_memory"]["healthy"] is True
            assert healthy_body["checks"]["postgres"]["healthy"] is True
            assert healthy_body["checks"]["qdrant"]["healthy"] is True

            async def failing_probe() -> tuple[bool, str]:
                return False, "Simulated Postgres outage"

            app.state.readiness_registry.register("postgres", failing_probe)
            degraded_resp = await client.get("/api/v1/health/ready")
            assert degraded_resp.status_code == 503
            degraded_body = degraded_resp.json()
            assert degraded_body["status"] == "not_ready"
            assert degraded_body["checks"]["postgres"]["healthy"] is False
            assert degraded_body["checks"]["postgres"]["detail"] == "Simulated Postgres outage"
    finally:
        await app.state.db_manager.dispose()


@pytest.mark.integration
async def test_readiness_returns_503_when_postgres_or_qdrant_unreachable(
    integration_settings: Settings,
) -> None:
    """Readiness returns 503 with structured diagnostics when Postgres or Qdrant is down."""
    bad_pg_settings = integration_settings.model_copy(
        update={
            "database_url": SecretStr(
                "postgresql+asyncpg://insightops:insightops_dev@127.0.0.1:59999/insightops_test"
            ),
            "database_readonly_url": SecretStr(
                "postgresql+asyncpg://insightops_ro:insightops_ro_dev@127.0.0.1:59999/insightops_test"
            ),
            "readiness_probe_timeout_seconds": 0.5,
        }
    )
    app_bad_pg = create_app(bad_pg_settings)
    try:
        transport = httpx.ASGITransport(app=app_bad_pg)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/v1/health/ready")
            assert resp.status_code == 503
            body = resp.json()
            assert body["status"] == "not_ready"
            assert body["checks"]["postgres"]["healthy"] is False
            assert body["checks"]["qdrant"]["healthy"] is True
    finally:
        await app_bad_pg.state.db_manager.dispose()

    bad_qdrant_settings = integration_settings.model_copy(
        update={
            "qdrant_url": "http://127.0.0.1:59998",
            "readiness_probe_timeout_seconds": 0.5,
        }
    )
    app_bad_qdrant = create_app(bad_qdrant_settings)
    try:
        transport = httpx.ASGITransport(app=app_bad_qdrant)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/v1/health/ready")
            assert resp.status_code == 503
            body = resp.json()
            assert body["status"] == "not_ready"
            assert body["checks"]["postgres"]["healthy"] is True
            assert body["checks"]["qdrant"]["healthy"] is False
    finally:
        await app_bad_qdrant.state.db_manager.dispose()


async def test_system_diagnostics_endpoint() -> None:
    """System diagnostics endpoint returns structured host telemetry."""
    app = create_app(_make_test_settings())
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/api/v1/system/diagnostics")
            assert response.status_code == 200
            body = response.json()
            assert body["snapshot"]["total_memory_mib"] > 0
            assert body["snapshot"]["process_rss_mib"] > 0
            assert body["pressure_status"] in {
                "healthy",
                "elevated_swap",
                "low_memory",
                "critical",
            }
    finally:
        await app.state.db_manager.dispose()


async def test_standardized_error_envelopes() -> None:
    """Domain, validation, HTTP, and unexpected errors return standardized JSON."""
    app = create_app(_make_test_settings())

    @app.get("/_test/domain-validation")
    async def raise_domain_validation() -> None:
        raise ResourceValidationError("Bad SQL syntax", details={"field": "query"})

    @app.get("/_test/service-unavailable")
    async def raise_service_unavailable() -> None:
        raise ServiceUnavailableError("Qdrant timeout")

    @app.get("/_test/config-error")
    async def raise_config_error() -> None:
        raise ConfigurationError("Missing setting")

    @app.get("/_test/query-param")
    async def require_int_param(limit: int = Query(ge=1)) -> dict[str, int]:
        return {"limit": limit}

    @app.get("/_test/unhandled")
    async def raise_unhandled() -> None:
        raise RuntimeError("sensitive internal stack detail")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_domain = await client.get(
                "/_test/domain-validation",
                headers={"X-Request-ID": "err-1"},
            )
            assert r_domain.status_code == 422
            assert r_domain.headers["X-Request-ID"] == "err-1"
            assert r_domain.json()["error_code"] == "VALIDATION_ERROR"
            assert r_domain.json()["details"] == {"field": "query"}
            assert r_domain.json()["request_id"] == "err-1"

            r_unavail = await client.get("/_test/service-unavailable")
            assert r_unavail.status_code == 503
            assert r_unavail.json()["error_code"] == "SERVICE_UNAVAILABLE"

            r_cfg = await client.get("/_test/config-error")
            assert r_cfg.status_code == 500
            assert r_cfg.json()["error_code"] == "CONFIGURATION_ERROR"

            r_val = await client.get("/_test/query-param?limit=not_an_int")
            assert r_val.status_code == 422
            assert r_val.json()["error_code"] == "REQUEST_VALIDATION_ERROR"
            assert isinstance(r_val.json()["details"], list)

            r_404 = await client.get("/api/v1/does-not-exist")
            assert r_404.status_code == 404
            assert r_404.json()["error_code"] == "HTTP_404"

            r_500 = await client.get("/_test/unhandled")
            assert r_500.status_code == 500
            body_500 = r_500.json()
            assert body_500["error_code"] == "INTERNAL_SERVER_ERROR"
            assert "sensitive internal stack detail" not in body_500["message"]
    finally:
        await app.state.db_manager.dispose()
