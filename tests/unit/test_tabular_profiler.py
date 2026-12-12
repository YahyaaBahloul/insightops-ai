"""Unit tests for embedded DuckDB tabular profiler and deterministic hashing."""

from pathlib import Path

import duckdb
import pytest

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceSourceType
from insightops.ingestion.tabular import DuckDBTabularProfiler, compute_file_sha256


def test_duckdb_profiles_csv_with_quantiles_nulls_and_date_ranges(tmp_path: Path) -> None:
    """DuckDBTabularProfiler computes schema, nulls, distincts, quantiles, and EvidenceRef."""
    csv_path = tmp_path / "quarterly_sales.csv"
    csv_path.write_text(
        "\n".join(
            [
                "order_date,region,revenue,cogs",
                "2026-01-15,EMEA,100.0,60.0",
                "2026-02-20,NA,200.0,110.0",
                "2026-03-10,EMEA,300.0,",
                "2026-03-28,APAC,400.0,210.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    profiler = DuckDBTabularProfiler()
    profile = profiler.profile(csv_path)
    profile_repeat = profiler.profile(csv_path)

    assert profile.format == "csv"
    assert profile.row_count == 4
    assert profile.column_count == 4
    assert profile.content_hash == compute_file_sha256(csv_path)
    assert profile.dataset_digest == profile_repeat.dataset_digest

    by_name = {col.name: col for col in profile.columns}
    assert by_name["region"].distinct_count == 3
    assert by_name["region"].null_count == 0

    cogs_col = by_name["cogs"]
    assert cogs_col.null_count == 1
    assert cogs_col.null_rate == pytest.approx(0.25)
    assert cogs_col.min_numeric == pytest.approx(60.0)
    assert cogs_col.max_numeric == pytest.approx(210.0)
    assert cogs_col.quantiles is not None
    assert cogs_col.quantiles["p50"] == pytest.approx(110.0)

    rev_col = by_name["revenue"]
    assert rev_col.quantiles is not None
    assert rev_col.quantiles["p25"] == pytest.approx(175.0)
    assert rev_col.quantiles["p50"] == pytest.approx(250.0)
    assert rev_col.quantiles["p75"] == pytest.approx(325.0)

    assert "order_date" in profile.date_ranges
    assert profile.date_ranges["order_date"].min_date == "2026-01-15"
    assert profile.date_ranges["order_date"].max_date == "2026-03-28"

    ev = profile.evidence_ref
    assert ev.source_type == EvidenceSourceType.SQL
    assert ev.source_id == "tabular:quarterly_sales.csv"
    assert ev.content_hash == profile.content_hash
    assert ev.row_digest == profile.dataset_digest
    assert ev.char_start is None and ev.char_end is None


def test_duckdb_profiles_parquet_and_detects_content_changes(tmp_path: Path) -> None:
    """DuckDBTabularProfiler supports Parquet files and changes digest on content edits."""
    parquet_a = tmp_path / "metrics_a.parquet"
    parquet_b = tmp_path / "metrics_b.parquet"

    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    (DATE '2026-01-01', 'Widget-A', 1200.50),
                    (DATE '2026-02-01', 'Widget-B', 2400.75),
                    (DATE '2026-03-01', 'Widget-A', 1800.25)
                ) AS t(report_date, sku, gross_margin)
            ) TO '{parquet_a}' (FORMAT PARQUET)
            """
        )
        conn.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    (DATE '2026-01-01', 'Widget-A', 9999.00),
                    (DATE '2026-02-01', 'Widget-B', 2400.75)
                ) AS t(report_date, sku, gross_margin)
            ) TO '{parquet_b}' (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()

    profiler = DuckDBTabularProfiler()
    prof_a = profiler.profile(parquet_a, source_id="sql:metrics_a")
    prof_b = profiler.profile(parquet_b)

    assert prof_a.format == "parquet"
    assert prof_a.row_count == 3
    assert prof_a.evidence_ref.source_id == "sql:metrics_a"
    assert prof_a.date_ranges["report_date"].min_date == "2026-01-01"
    assert prof_a.date_ranges["report_date"].max_date == "2026-03-01"
    assert prof_a.dataset_digest != prof_b.dataset_digest
    assert prof_a.content_hash != prof_b.content_hash


def test_duckdb_profiler_rejects_missing_or_unsupported_files(tmp_path: Path) -> None:
    """Missing files and non-CSV/Parquet files raise ResourceValidationError."""
    profiler = DuckDBTabularProfiler()

    with pytest.raises(ResourceValidationError):
        profiler.profile(tmp_path / "does_not_exist.csv")

    bad_file = tmp_path / "payload.json"
    bad_file.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(ResourceValidationError):
        profiler.profile(bad_file)

    with pytest.raises(ResourceValidationError):
        compute_file_sha256(tmp_path / "missing.bin")
