"""Unit tests for SQLAlchemy metadata, Qdrant/DB readiness probes, and API dependencies."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from insightops.api.dependencies import (
    get_db_manager,
    get_db_session,
    get_readonly_db_session,
)
from insightops.api.v1.health import check_qdrant_health
from insightops.core.config import AppEnvironment, Settings
from insightops.persistence import Base, DatabaseManager


def test_sqlalchemy_metadata_tables_constraints_and_trigram_index() -> None:
    """Base.metadata defines all canonical and ingestion tables, constraints, and GIN index."""
    expected_tables = {
        "entities",
        "entity_aliases",
        "kg_nodes",
        "kg_edges",
        "investigations",
        "audit_logs",
        "ingestion_jobs",
        "source_documents",
        "document_chunks",
    }
    assert set(Base.metadata.tables.keys()) == expected_tables

    chunks_table = Base.metadata.tables["document_chunks"]
    chunk_checks = {c.name for c in chunks_table.constraints if c.name is not None}
    assert "ck_document_chunks_document_chunks_span_order" in chunk_checks
    assert "ck_document_chunks_document_chunks_page_number" in chunk_checks

    aliases_table = Base.metadata.tables["entity_aliases"]
    index_names = {str(idx.name): idx for idx in aliases_table.indexes}
    assert "ix_entity_aliases_alias_trgm" in index_names
    trgm_index = index_names["ix_entity_aliases_alias_trgm"]
    assert trgm_index.dialect_options["postgresql"]["using"] == "gin"
    assert trgm_index.dialect_options["postgresql"]["ops"] == {"alias": "gin_trgm_ops"}

    kg_edges_table = Base.metadata.tables["kg_edges"]
    fk_targets = {fk.column.table.name for fk in kg_edges_table.foreign_keys}
    assert fk_targets == {"kg_nodes"}
    check_names = {c.name for c in kg_edges_table.constraints if c.name is not None}
    assert "ck_kg_edges_kg_edges_no_self_loop" in check_names
    assert "ck_kg_edges_kg_edges_weight_range" in check_names
    assert "ck_kg_edges_kg_edges_temporal_order" in check_names


async def test_check_qdrant_health_branches() -> None:
    """check_qdrant_health handles 200, non-200, API key headers, and transport errors."""
    captured_headers: dict[str, str] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        assert request.url.path == "/readyz"
        return httpx.Response(200, text="all shards are ready")

    settings_with_key = Settings(
        _env_file=None,
        app_env=AppEnvironment.TEST,
        qdrant_url="http://qdrant.test:6333/",
        qdrant_api_key=SecretStr("test-key-123"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        healthy, detail = await check_qdrant_health(settings_with_key, client=client)
    assert healthy is True
    assert "HTTP 200" in detail
    assert captured_headers.get("api-key") == "test-key-123"

    def err_status_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="not ready")

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_status_handler)) as client:
        healthy, detail = await check_qdrant_health(settings_with_key, client=client)
    assert healthy is False
    assert "HTTP 503" in detail

    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_err_handler)) as client:
        healthy, detail = await check_qdrant_health(settings_with_key, client=client)
    assert healthy is False
    assert "ConnectError" in detail


async def test_database_manager_health_timeout_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """DatabaseManager.check_health reports timeout and connection failures cleanly."""
    settings = Settings(
        _env_file=None,
        app_env=AppEnvironment.TEST,
        database_url=SecretStr(
            "postgresql+asyncpg://insightops:insightops_dev@127.0.0.1:59999/insightops"
        ),
        database_readonly_url=SecretStr(
            "postgresql+asyncpg://insightops_ro:insightops_ro_dev@127.0.0.1:59999/insightops"
        ),
        readiness_probe_timeout_seconds=0.5,
    )
    manager = DatabaseManager(settings)
    try:
        healthy, detail = await manager.check_health(timeout_seconds=0.5)
        assert healthy is False
        assert "PostgreSQL unavailable" in detail or "timed out" in detail

        async def raise_timeout(awaitable: Any, timeout: float) -> None:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise TimeoutError

        monkeypatch.setattr("insightops.persistence.database.asyncio.wait_for", raise_timeout)
        timed_out, timeout_detail = await manager.check_health()
        assert timed_out is False
        assert "timed out" in timeout_detail
    finally:
        await manager.dispose()


async def test_api_db_dependencies() -> None:
    """FastAPI dependency helpers resolve DatabaseManager and yield sessions."""

    class _FakeSessionCtx:
        def __init__(self, marker: str) -> None:
            self._marker = marker

        async def __aenter__(self) -> str:
            return self._marker

        async def __aexit__(self, *args: object) -> None:
            return None

    fake_manager: Any = SimpleNamespace(
        session=lambda: _FakeSessionCtx("rw-session"),
        readonly_session=lambda: _FakeSessionCtx("ro-session"),
        dispose=AsyncMock(),
    )
    fake_request: Any = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(db_manager=fake_manager))
    )

    assert get_db_manager(fake_request) is fake_manager

    rw_items: list[Any] = [s async for s in get_db_session(fake_request)]
    ro_items: list[Any] = [s async for s in get_readonly_db_session(fake_request)]
    assert rw_items == ["rw-session"]
    assert ro_items == ["ro-session"]
