"""Swappable local LLM ModelProvider abstractions, Ollama implementation, and benchmarking."""

from insightops.intelligence.llm.ollama import (
    OllamaModelProvider,
    build_docling_flush_hook,
    create_docling_parser_with_flush,
)
from insightops.intelligence.llm.protocol import (
    LLMMessage,
    LLMResponse,
    LLMUsage,
    ModelProvider,
    StructuredOutputError,
    StructuredResponse,
)
from insightops.intelligence.llm.tracking import (
    BenchmarkCaseResult,
    BenchmarkRunSummary,
    BenchmarkTracker,
    aggregate_benchmark_summary,
)

__all__ = [
    "BenchmarkCaseResult",
    "BenchmarkRunSummary",
    "BenchmarkTracker",
    "LLMMessage",
    "LLMResponse",
    "LLMUsage",
    "ModelProvider",
    "OllamaModelProvider",
    "StructuredOutputError",
    "StructuredResponse",
    "aggregate_benchmark_summary",
    "build_docling_flush_hook",
    "create_docling_parser_with_flush",
]
