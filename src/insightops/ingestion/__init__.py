"""Data ingestion: DuckDB tabular profiling, two-tier document parsing, chunking, and lineage."""

from insightops.ingestion.chunking import ChunkingConfig, DeterministicChunker
from insightops.ingestion.parsers import (
    BeforeParseHook,
    DoclingParser,
    DocumentParser,
    ExtractedTable,
    FastDocumentParser,
    FastDocxParser,
    FastPdfParser,
    ParsedDocument,
    ParsedPage,
)
from insightops.ingestion.pipeline import (
    DocumentIngestionResult,
    IngestionPipeline,
    TabularIngestionResult,
)
from insightops.ingestion.tabular import (
    ColumnProfile,
    DateRange,
    DuckDBTabularProfiler,
    TabularDatasetProfile,
    compute_file_sha256,
)

__all__ = [
    "BeforeParseHook",
    "ChunkingConfig",
    "ColumnProfile",
    "DateRange",
    "DeterministicChunker",
    "DoclingParser",
    "DocumentIngestionResult",
    "DocumentParser",
    "DuckDBTabularProfiler",
    "ExtractedTable",
    "FastDocumentParser",
    "FastDocxParser",
    "FastPdfParser",
    "IngestionPipeline",
    "ParsedDocument",
    "ParsedPage",
    "TabularDatasetProfile",
    "TabularIngestionResult",
    "compute_file_sha256",
]
