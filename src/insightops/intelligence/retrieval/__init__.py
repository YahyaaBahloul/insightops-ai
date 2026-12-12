"""Hybrid dense+sparse embedding, Qdrant RRF retrieval, and cross-encoder reranking."""

from insightops.intelligence.retrieval.embeddings import (
    DEFAULT_DENSE_DIMENSION,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_SPARSE_MODEL,
    DenseEmbedder,
    FastEmbedDenseEmbedder,
    FastEmbedReranker,
    FastEmbedSparseEmbedder,
    Reranker,
    SparseEmbedder,
    SparseVectorData,
)
from insightops.intelligence.retrieval.hybrid import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    HybridRetriever,
    RetrievalFilter,
    RetrievedChunk,
    build_qdrant_filter,
)

__all__ = [
    "DEFAULT_DENSE_DIMENSION",
    "DEFAULT_DENSE_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_SPARSE_MODEL",
    "DENSE_VECTOR_NAME",
    "SPARSE_VECTOR_NAME",
    "DenseEmbedder",
    "FastEmbedDenseEmbedder",
    "FastEmbedReranker",
    "FastEmbedSparseEmbedder",
    "HybridRetriever",
    "Reranker",
    "RetrievalFilter",
    "RetrievedChunk",
    "SparseEmbedder",
    "SparseVectorData",
    "build_qdrant_filter",
]
