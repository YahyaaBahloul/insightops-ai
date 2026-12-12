"""Embedded read-only DuckDB profiler for CSV and Parquet datasets."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType

TabularFormat = Literal["csv", "parquet"]

_HASH_CHUNK_BYTES = 65_536
_NUMERIC_TYPE_PREFIXES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "NUMERIC",
    "REAL",
)
_TEMPORAL_TYPE_PREFIXES = ("DATE", "TIMESTAMP")


def compute_file_sha256(path: Path) -> str:
    """Stream a file in 64 KiB chunks and return its lowercase SHA-256 hex digest."""
    if not path.is_file():
        raise ResourceValidationError(
            f"Source file does not exist: {path}",
            details={"path": str(path)},
        )
    hasher = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _is_numeric_type(duckdb_type: str) -> bool:
    upper = duckdb_type.upper()
    return any(upper.startswith(prefix) for prefix in _NUMERIC_TYPE_PREFIXES)


def _is_temporal_type(duckdb_type: str) -> bool:
    upper = duckdb_type.upper()
    return any(upper.startswith(prefix) for prefix in _TEMPORAL_TYPE_PREFIXES)


def _stringify_scalar(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _detect_tabular_format(path: Path) -> TabularFormat:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".parquet":
        return "parquet"
    raise ResourceValidationError(
        f"Unsupported tabular format '{suffix}'; expected .csv or .parquet.",
        details={"path": str(path), "suffix": suffix},
    )


class DateRange(BaseModel):
    """Minimum and maximum ISO-8601 values observed in a temporal column."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_date: str
    max_date: str


class ColumnProfile(BaseModel):
    """Per-column statistical profile computed by DuckDB without loading into RAM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    data_type: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    null_count: int = Field(ge=0)
    null_rate: float = Field(ge=0.0, le=1.0)
    distinct_count: int = Field(ge=0)
    min_value: str | None = None
    max_value: str | None = None
    min_numeric: float | None = None
    max_numeric: float | None = None
    quantiles: dict[str, float] | None = None
    date_min: str | None = None
    date_max: str | None = None


class TabularDatasetProfile(BaseModel):
    """Complete deterministic schema, statistical summary, and EvidenceRef for a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_uri: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    format: TabularFormat
    file_size_bytes: int = Field(ge=0)
    content_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    dataset_digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    columns: tuple[ColumnProfile, ...]
    date_ranges: dict[str, DateRange] = Field(default_factory=dict)
    evidence_ref: EvidenceRef


class DuckDBTabularProfiler:
    """Zero-daemon embedded DuckDB profiler for CSV and Parquet files."""

    def __init__(self, *, memory_limit: str = "256MB", threads: int = 2) -> None:
        self._memory_limit = memory_limit
        self._threads = threads

    def profile(
        self,
        path: Path,
        *,
        source_id: str | None = None,
    ) -> TabularDatasetProfile:
        """Profile a CSV or Parquet file directly via DuckDB and return provenance metadata."""
        resolved = path.resolve()
        fmt = _detect_tabular_format(resolved)
        content_hash = compute_file_sha256(resolved)
        file_size = resolved.stat().st_size

        conn = duckdb.connect(":memory:")
        try:
            conn.execute(f"SET memory_limit = '{self._memory_limit}'")
            conn.execute(f"SET threads = {int(self._threads)}")
            relation = (
                conn.read_csv(str(resolved)) if fmt == "csv" else conn.read_parquet(str(resolved))
            )
            relation.create_view("_insightops_src", replace=True)

            schema_rows = conn.execute("DESCRIBE _insightops_src").fetchall()
            row_count_row = conn.execute("SELECT COUNT(*) FROM _insightops_src").fetchone()
            row_count = int(row_count_row[0]) if row_count_row is not None else 0

            column_profiles: list[ColumnProfile] = []
            date_ranges: dict[str, DateRange] = {}

            for schema_row in schema_rows:
                col_name = str(schema_row[0])
                col_type = str(schema_row[1])
                quoted = _quote_ident(col_name)

                base_stats = conn.execute(
                    f"""
                    SELECT
                        COUNT(*) - COUNT({quoted}) AS null_count,
                        COUNT(DISTINCT {quoted}) AS distinct_count,
                        MIN({quoted}) AS min_val,
                        MAX({quoted}) AS max_val
                    FROM _insightops_src
                    """
                ).fetchone()
                assert base_stats is not None
                null_count = int(base_stats[0])
                distinct_count = int(base_stats[1])
                raw_min = base_stats[2]
                raw_max = base_stats[3]
                null_rate = round(null_count / row_count, 6) if row_count > 0 else 0.0

                min_numeric: float | None = None
                max_numeric: float | None = None
                quantiles: dict[str, float] | None = None
                date_min: str | None = None
                date_max: str | None = None

                if _is_numeric_type(col_type) and row_count > null_count:
                    q_row = conn.execute(
                        f"""
                        SELECT
                            CAST(MIN({quoted}) AS DOUBLE),
                            CAST(MAX({quoted}) AS DOUBLE),
                            CAST(quantile_cont({quoted}, 0.25) AS DOUBLE),
                            CAST(quantile_cont({quoted}, 0.50) AS DOUBLE),
                            CAST(quantile_cont({quoted}, 0.75) AS DOUBLE),
                            CAST(quantile_cont({quoted}, 0.95) AS DOUBLE)
                        FROM _insightops_src
                        WHERE {quoted} IS NOT NULL
                        """
                    ).fetchone()
                    if q_row is not None and q_row[0] is not None:
                        min_numeric = round(float(q_row[0]), 6)
                        max_numeric = round(float(q_row[1]), 6)
                        quantiles = {
                            "p25": round(float(q_row[2]), 6),
                            "p50": round(float(q_row[3]), 6),
                            "p75": round(float(q_row[4]), 6),
                            "p95": round(float(q_row[5]), 6),
                        }

                if _is_temporal_type(col_type) and raw_min is not None and raw_max is not None:
                    date_min = _stringify_scalar(raw_min)
                    date_max = _stringify_scalar(raw_max)
                    if date_min is not None and date_max is not None:
                        date_ranges[col_name] = DateRange(min_date=date_min, max_date=date_max)

                column_profiles.append(
                    ColumnProfile(
                        name=col_name,
                        data_type=col_type,
                        row_count=row_count,
                        null_count=null_count,
                        null_rate=null_rate,
                        distinct_count=distinct_count,
                        min_value=_stringify_scalar(raw_min),
                        max_value=_stringify_scalar(raw_max),
                        min_numeric=min_numeric,
                        max_numeric=max_numeric,
                        quantiles=quantiles,
                        date_min=date_min,
                        date_max=date_max,
                    )
                )
        finally:
            conn.close()

        digest_payload = {
            "content_hash": content_hash,
            "format": fmt,
            "row_count": row_count,
            "columns": [col.model_dump(mode="json") for col in column_profiles],
        }
        canonical_json = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"))
        dataset_digest = sha256(canonical_json.encode("utf-8")).hexdigest()

        resolved_source_id = source_id or f"tabular:{resolved.name}"
        col_summary = ", ".join(f"{c.name}:{c.data_type}" for c in column_profiles[:8])
        excerpt = (
            f"{resolved.name} ({fmt}, {row_count} rows, {len(column_profiles)} cols: {col_summary})"
        )
        evidence_ref = EvidenceRef(
            source_type=EvidenceSourceType.SQL,
            source_id=resolved_source_id,
            content_hash=content_hash,
            row_digest=dataset_digest,
            excerpt=excerpt[:4000],
        )

        return TabularDatasetProfile(
            source_uri=resolved.as_uri(),
            filename=resolved.name,
            format=fmt,
            file_size_bytes=file_size,
            content_hash=content_hash,
            dataset_digest=dataset_digest,
            row_count=row_count,
            column_count=len(column_profiles),
            columns=tuple(column_profiles),
            date_ranges=date_ranges,
            evidence_ref=evidence_ref,
        )
