"""Unit tests for SafeSQLTool sqlglot AST guard, row capping, and ToolRegistry fingerprinting."""

from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from insightops.agents.tools import (
    SafeSQLTool,
    ToolCallRequest,
    ToolRegistry,
    compute_tool_fingerprint,
    validate_sql_query,
)
from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceSourceType


@pytest.mark.parametrize(
    "valid_sql",
    [
        "SELECT id, canonical_name FROM entities LIMIT 10",
        "WITH cte AS (SELECT id FROM entities) SELECT COUNT(*) AS total FROM cte",
        "SELECT 1 AS a UNION SELECT 2 AS a",
        "SELECT region, SUM(revenue) FROM sales GROUP BY region ORDER BY region",
    ],
)
def test_validate_sql_allows_readonly_select_and_with_queries(valid_sql: str) -> None:
    """Valid single-statement SELECT/WITH/UNION queries pass AST validation."""
    normalized = validate_sql_query(valid_sql)
    assert len(normalized) > 0


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "   ",
        "SELECT 1; DROP TABLE entities;",
        "SELECT 1; SELECT 2;",
        "INSERT INTO entities (id) VALUES ('1')",
        "UPDATE entities SET canonical_name = 'hacked'",
        "DELETE FROM entities WHERE id = '1'",
        "DROP TABLE entities",
        "ALTER TABLE entities ADD COLUMN hacked TEXT",
        "TRUNCATE TABLE entities",
        "CREATE TABLE hacked (id INT)",
        "GRANT ALL PRIVILEGES ON TABLE entities TO PUBLIC",
        "COPY entities TO '/tmp/dump.csv'",
        "EXECUTE malicious_plan",
        "SELECT * INTO temp_leak FROM entities",
        "SELECT * FROM entities FOR UPDATE",
        "WITH d AS (DELETE FROM entities RETURNING *) SELECT * FROM d",
        "SELECT pg_sleep(10)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_terminate_backend(1234)",
        "SELECT dblink('host=evil', 'SELECT 1')",
        "SELECT set_config('default_transaction_read_only', 'off', false)",
        "SELECT lo_import('/etc/passwd')",
    ],
)
def test_validate_sql_rejects_injection_ddl_dml_and_unsafe_functions(malicious_sql: str) -> None:
    """All DDL, DML, multi-statement injections, and unsafe functions are blocked by sqlglot."""
    with pytest.raises(ResourceValidationError):
        validate_sql_query(malicious_sql)


async def test_safe_sql_tool_executes_readonly_caps_rows_and_emits_evidence_ref() -> None:
    """SafeSQLTool executes via readonly_session, caps rows, and computes deterministic digests."""

    class _FakeResult:
        def keys(self) -> list[str]:
            return ["region", "amount"]

        def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
            assert size == 3  # max_rows=2 -> fetches 2 + 1 to detect truncation
            return [
                ("EMEA", Decimal("120.50")),
                ("NA", Decimal("250.00")),
                ("APAC", Decimal("99.99")),
            ]

    class _FakeSession:
        async def execute(self, stmt: Any) -> _FakeResult:
            return _FakeResult()

    class _FakeCtx:
        async def __aenter__(self) -> _FakeSession:
            return _FakeSession()

        async def __aexit__(self, *args: object) -> None:
            return None

    fake_db: Any = SimpleNamespace(readonly_session=lambda: _FakeCtx())
    tool = SafeSQLTool(fake_db, default_max_rows=50)

    res = await tool.execute("SELECT region, amount FROM ledger", max_rows=2)
    assert res.row_count == 2
    assert res.truncated is True
    assert res.columns == ("region", "amount")
    assert res.rows[0] == {"region": "EMEA", "amount": 120.5}
    assert res.evidence_ref.source_type == EvidenceSourceType.SQL
    assert res.evidence_ref.content_hash == res.query_hash
    assert res.evidence_ref.row_digest == res.row_digest

    with pytest.raises(ResourceValidationError):
        await tool.execute("SELECT 1", max_rows=0)


async def test_tool_registry_fingerprinting_blocks_duplicate_calls() -> None:
    """Identical tool calls with reordered JSON keys produce identical SHA-256 fingerprints."""
    fp1 = compute_tool_fingerprint("sql_query", {"sql": "SELECT 1", "max_rows": 10})
    fp2 = compute_tool_fingerprint("SQL_QUERY", {"max_rows": 10, "sql": "SELECT 1"})
    assert fp1 == fp2

    fake_sql_tool = SimpleNamespace(
        name="sql_query",
        description="Safe SQL",
        execute=AsyncMock(),
    )
    fake_result = SimpleNamespace(
        row_count=1,
        evidence_ref=SimpleNamespace(source_id="sql:query:abc"),
        model_dump=lambda mode="json": {"rows": [{"x": 1}]},
    )
    fake_sql_tool.execute.return_value = fake_result

    registry = ToolRegistry(sql_tool=fake_sql_tool)  # type: ignore[arg-type]
    assert len(registry.describe_tools()) == 1

    seen: set[str] = set()
    req = ToolCallRequest(tool_name="sql_query", args={"sql": "SELECT 1"})
    first = await registry.execute(req, seen_fingerprints=seen)
    second = await registry.execute(req, seen_fingerprints=seen)

    assert first.skipped_duplicate is False
    assert second.skipped_duplicate is True
    assert second.error == "duplicate_tool_call_blocked"
    assert first.fingerprint == second.fingerprint
    fake_sql_tool.execute.assert_awaited_once()


async def test_safe_sql_tool_get_schema_catalog_and_registry_summary() -> None:
    """SafeSQLTool.get_schema_catalog lists domain tables via insightops_ro and hides internals."""

    class _FakeSchemaResult:
        def fetchall(self) -> list[tuple[str, str, str]]:
            return [
                ("alembic_version", "version_num", "character varying"),
                ("audit_logs", "id", "uuid"),
                ("demo_ft_regional_placements", "region", "character varying"),
                ("demo_ft_regional_placements", "placed_count", "integer"),
                ("demo_ft_subsidy_disbursements", "dossier_id", "character varying"),
                ("demo_ft_subsidy_disbursements", "disbursed_eur", "double precision"),
            ]

    class _FakeSession:
        async def execute(self, stmt: Any) -> Any:
            sql_text = str(stmt)
            if "information_schema.columns" in sql_text:
                return _FakeSchemaResult()
            return SimpleNamespace(fetchall=lambda: [("2026-Q2",), ("2026-Q3",)])

    class _FakeCtx:
        async def __aenter__(self) -> _FakeSession:
            return _FakeSession()

        async def __aexit__(self, *args: object) -> None:
            return None

    fake_db: Any = SimpleNamespace(readonly_session=lambda: _FakeCtx())
    tool = SafeSQLTool(fake_db)

    domain_tables = await tool.get_schema_catalog()
    assert [t.table_name for t in domain_tables] == [
        "demo_ft_regional_placements",
        "demo_ft_subsidy_disbursements",
    ]
    assert "demo_ft_regional_placements(" in domain_tables[0].format_compact()
    assert "'2026-Q2'" in domain_tables[0].format_compact()

    all_tables = await tool.get_schema_catalog(include_internal=True)
    assert len(all_tables) == 4

    registry = ToolRegistry(sql_tool=tool)
    summary = await registry.get_sql_schema_summary()
    assert "demo_ft_regional_placements" in summary
    assert "demo_ft_subsidy_disbursements" in summary
    assert "alembic_version" not in summary

    from insightops.agents.tools import KnowledgeGraphTool

    kg_tool = KnowledgeGraphTool(fake_db)
    with pytest.raises(ResourceValidationError, match="entity_query"):
        await kg_tool.traverse("   ")


def test_find_single_period_filter_gap_detects_missing_baseline_period() -> None:
    """Single-period query over a multi-period rate table emits a baseline-recovery hint."""
    from insightops.agents.tools import TableSchemaInfo, find_single_period_filter_gap

    catalog = [
        TableSchemaInfo(
            table_name="regional_kpis",
            columns=(
                ("region", "character varying"),
                ("period", "character varying"),
                ("placed_count", "integer"),
                ("cohort_size", "integer"),
            ),
            sample_values={
                "region": ("North", "South"),
                "period": ("2026-Q2", "2026-Q3"),
            },
        )
    ]
    single_period_rows = [
        {"region": "North", "period": "2026-Q3", "placed_count": 320, "cohort_size": 500},
        {"region": "South", "period": "2026-Q3", "placed_count": 545, "cohort_size": 1500},
    ]
    hint = find_single_period_filter_gap(
        "SELECT * FROM regional_kpis WHERE period = '2026-Q3'",
        single_period_rows,
        catalog,
    )
    assert hint is not None
    assert "regional_kpis" in hint
    assert "SELECT * FROM regional_kpis LIMIT 50" in hint

    # When both periods are returned, no baseline gap exists
    two_period_rows = [
        *single_period_rows,
        {"region": "North", "period": "2026-Q2", "placed_count": 600, "cohort_size": 1000},
        {"region": "South", "period": "2026-Q2", "placed_count": 320, "cohort_size": 1000},
    ]
    assert (
        find_single_period_filter_gap(
            "SELECT * FROM regional_kpis LIMIT 50",
            two_period_rows,
            catalog,
        )
        is None
    )
