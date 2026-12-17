"""Safe two-barrier SQL tool: sqlglot AST validation + read-only Postgres execution."""

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from typing import Any
from uuid import UUID

import sqlglot
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlglot import exp
from sqlglot.errors import ParseError

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.persistence.database import DatabaseManager

_ALLOWED_ROOT_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

_FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Merge,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Copy,
    exp.Grant,
    exp.Revoke,
    exp.Set,
    exp.Into,
    exp.Lock,
)

_FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "set_config",
        "query_to_xml",
        "copy_to",
        "copy_from",
    }
)


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def validate_sql_query(sql: str) -> str:
    """Validate SQL strictly allows a single read-only SELECT/WITH query via sqlglot AST."""
    stripped = sql.strip()
    if not stripped:
        raise ResourceValidationError(
            "SQL query must not be blank.",
            details={"reason": "empty_sql"},
        )

    try:
        parsed_statements = sqlglot.parse(stripped, read="postgres")
    except ParseError as exc:
        raise ResourceValidationError(
            f"SQL failed PostgreSQL syntax parsing: {exc}",
            details={"reason": "parse_error"},
        ) from exc

    non_empty = [stmt for stmt in parsed_statements if stmt is not None]
    if len(non_empty) != 1:
        raise ResourceValidationError(
            f"Expected exactly 1 SQL statement, found {len(non_empty)} (multi-statement rejected).",
            details={"reason": "multi_statement", "statement_count": len(non_empty)},
        )

    root = non_empty[0]
    if not isinstance(root, _ALLOWED_ROOT_EXPRESSIONS):
        raise ResourceValidationError(
            f"Forbidden SQL statement type '{type(root).__name__}'; "
            "only read-only SELECT / WITH queries are permitted.",
            details={"reason": "disallowed_root", "statement_type": type(root).__name__},
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSIONS):
            raise ResourceValidationError(
                f"Forbidden SQL clause or statement '{type(node).__name__}' detected in query AST.",
                details={"reason": "forbidden_ast_node", "node_type": type(node).__name__},
            )
        if isinstance(node, exp.Anonymous):
            fn_name = node.name.strip().lower()
            if fn_name in _FORBIDDEN_FUNCTIONS:
                raise ResourceValidationError(
                    f"Forbidden SQL function '{fn_name}' is blocked for read-only safety.",
                    details={"reason": "forbidden_function", "function": fn_name},
                )
        elif isinstance(node, exp.Func):
            fn_key = str(node.sql_name() or "").strip().lower()  # type: ignore[no-untyped-call]
            if fn_key in _FORBIDDEN_FUNCTIONS:
                raise ResourceValidationError(
                    f"Forbidden SQL function '{fn_key}' is blocked for read-only safety.",
                    details={"reason": "forbidden_function", "function": fn_key},
                )

    return root.sql(dialect="postgres")


_INTERNAL_PLATFORM_TABLES: frozenset[str] = frozenset(
    {
        "alembic_version",
        "audit_logs",
        "document_chunks",
        "entities",
        "entity_aliases",
        "ingestion_jobs",
        "investigations",
        "kg_edges",
        "kg_nodes",
        "source_documents",
    }
)


_TEMPORAL_COL_HINTS: tuple[str, ...] = (
    "period",
    "quarter",
    "month",
    "year",
    "date",
    "semester",
    "week",
)
_PERIOD_VAL_RE = re.compile(r"^(\d{4}(-?(Q[1-4]|[01]\d|S[12]))?|Q[1-4])$", re.IGNORECASE)


def find_single_period_filter_gap(
    normalized_sql: str,
    rows: Sequence[Mapping[str, Any]],
    catalog: Sequence["TableSchemaInfo"],
) -> str | None:
    """Detect when a SQL query over a multi-period rate table returned only 1 period."""
    if not rows or not catalog:
        return None
    try:
        parsed = sqlglot.parse_one(normalized_sql, read="postgres")
    except ParseError:
        return None

    queried_tables = {tbl.name.lower() for tbl in parsed.find_all(exp.Table) if tbl.name}
    if not queried_tables:
        return None

    catalog_by_name = {info.table_name.lower(): info for info in catalog}
    for tname in sorted(queried_tables):
        info = catalog_by_name.get(tname)
        if info is None:
            continue

        numeric_cols = [
            col
            for col, dtype in info.columns
            if any(
                tok in dtype.lower()
                for tok in ("int", "numeric", "decimal", "double", "real", "float")
            )
        ]
        if len(numeric_cols) < 2:
            continue

        period_col: str | None = None
        for col, _ in info.columns:
            vals = info.sample_values.get(col, ())
            if len(vals) < 2:
                continue
            if any(h in col.lower() for h in _TEMPORAL_COL_HINTS) or all(
                _PERIOD_VAL_RE.match(v) for v in vals
            ):
                period_col = col
                break
        if period_col is None or period_col not in rows[0]:
            continue

        has_segment_col = any(
            col != period_col and len(info.sample_values.get(col, ())) >= 2
            for col, _ in info.columns
        )
        if not has_segment_col:
            continue

        observed_periods = sorted(
            {str(row[period_col]).strip() for row in rows if row.get(period_col) is not None}
        )
        if len(observed_periods) == 1:
            all_periods = list(info.sample_values[period_col])
            return (
                f"Table '{info.table_name}' contains multiple periods {all_periods}, "
                f"but your SQL query returned only 1 period ({observed_periods[0]!r}), "
                "preventing period-over-period trend and Simpson's Paradox mix-shift analysis. "
                f"Run `SELECT * FROM {info.table_name} LIMIT 50` without filtering '{period_col}'."
            )
    return None


class TableSchemaInfo(BaseModel):
    """Read-only PostgreSQL table and column catalog entry for LLM SQL planning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table_name: str = Field(min_length=1)
    columns: tuple[tuple[str, str], ...] = ()
    sample_values: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    def format_compact(self) -> str:
        """Format as compact `table_name(col1: type [vals], ...)` for 4B context efficiency."""
        parts: list[str] = []
        for name, dtype in self.columns:
            vals = self.sample_values.get(name)
            if vals:
                joined = ", ".join(repr(v) for v in vals)
                parts.append(f"{name}: {dtype} [{joined}]")
            else:
                parts.append(f"{name}: {dtype}")
        return f"{self.table_name}({', '.join(parts)})"


class SQLQueryResult(BaseModel):
    """Typed, provenance-backed result returned by SafeSQLTool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalized_sql: str = Field(min_length=1)
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    row_count: int = Field(ge=0)
    truncated: bool = False
    query_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    row_digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    evidence_ref: EvidenceRef


class SafeSQLTool:
    """Two-barrier SQL runner: sqlglot AST guard + read-only Postgres session (`insightops_ro`)."""

    name: str = "sql_query"
    description: str = (
        "Execute a read-only PostgreSQL SELECT/WITH query against structured tables "
        "(protected by sqlglot AST validation, insightops_ro role, 5s timeout, and row cap)."
    )

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        default_max_rows: int = 100,
        excluded_tables: frozenset[str] = _INTERNAL_PLATFORM_TABLES,
    ) -> None:
        if default_max_rows < 1 or default_max_rows > 1000:
            raise ValueError("default_max_rows must be between 1 and 1000")
        self._db_manager = db_manager
        self._default_max_rows = default_max_rows
        self._excluded_tables = excluded_tables

    async def get_schema_catalog(
        self,
        *,
        include_internal: bool = False,
    ) -> list[TableSchemaInfo]:
        """Inspect live public PostgreSQL tables & columns via read-only `insightops_ro`."""
        query = text(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
            ORDER BY table_name, ordinal_position
            """
        )
        async with self._db_manager.readonly_session() as session:
            result = await session.execute(query)
            rows = result.fetchall()

            grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for row in rows:
                tname = str(row[0])
                if not include_internal and tname in self._excluded_tables:
                    continue
                grouped[tname].append((str(row[1]), str(row[2])))

            catalog: list[TableSchemaInfo] = []
            for tname, cols in sorted(grouped.items()):
                sample_values: dict[str, tuple[str, ...]] = {}
                quoted_table = '"' + tname.replace('"', '""') + '"'
                for col_name, col_type in cols:
                    if "char" not in col_type.lower() and "text" not in col_type.lower():
                        continue
                    quoted_col = '"' + col_name.replace('"', '""') + '"'
                    try:
                        distinct_res = await session.execute(
                            text(
                                f"SELECT DISTINCT {quoted_col} FROM {quoted_table} "
                                f"WHERE {quoted_col} IS NOT NULL ORDER BY {quoted_col} LIMIT 6"
                            )
                        )
                        vals = tuple(str(r[0]) for r in distinct_res.fetchall())
                        if vals:
                            sample_values[col_name] = vals
                    except Exception:
                        continue
                catalog.append(
                    TableSchemaInfo(
                        table_name=tname,
                        columns=tuple(cols),
                        sample_values=sample_values,
                    )
                )

        return catalog

    async def execute(
        self,
        sql: str,
        *,
        max_rows: int | None = None,
    ) -> SQLQueryResult:
        """Validate SQL AST, execute read-only, cap rows, and emit a validated EvidenceRef."""
        cap = max_rows if max_rows is not None else self._default_max_rows
        if cap < 1 or cap > 1000:
            raise ResourceValidationError(
                f"max_rows must be between 1 and 1000 (got {cap}).",
                details={"max_rows": cap},
            )

        normalized_sql = validate_sql_query(sql)
        query_hash = sha256(normalized_sql.encode("utf-8")).hexdigest()

        try:
            async with self._db_manager.readonly_session() as session:
                result = await session.execute(text(normalized_sql))
                columns = tuple(map(str, result.keys()))
                raw_rows = result.fetchmany(cap + 1)
        except DBAPIError as exc:
            raise ResourceValidationError(
                f"Read-only PostgreSQL execution rejected query: {exc.orig or exc}",
                details={"reason": "db_execution_error", "query_hash": query_hash[:16]},
            ) from exc

        truncated = len(raw_rows) > cap
        bounded_raw = raw_rows[:cap]
        rows: list[dict[str, Any]] = [
            {col: _json_safe_value(val) for col, val in zip(columns, row, strict=True)}
            for row in bounded_raw
        ]

        canonical_payload = json.dumps(
            {"columns": list(columns), "rows": rows},
            sort_keys=True,
            separators=(",", ":"),
        )
        row_digest = sha256(canonical_payload.encode("utf-8")).hexdigest()

        preview = json.dumps(rows[:3], ensure_ascii=False)
        excerpt = f"SQL ({len(rows)} rows): {normalized_sql[:240]} | sample={preview[:600]}"
        evidence_ref = EvidenceRef(
            source_type=EvidenceSourceType.SQL,
            source_id=f"sql:query:{query_hash[:12]}",
            content_hash=query_hash,
            row_digest=row_digest,
            excerpt=excerpt[:4000],
        )

        return SQLQueryResult(
            normalized_sql=normalized_sql,
            columns=columns,
            rows=tuple(rows),
            row_count=len(rows),
            truncated=truncated,
            query_hash=query_hash,
            row_digest=row_digest,
            evidence_ref=evidence_ref,
        )
