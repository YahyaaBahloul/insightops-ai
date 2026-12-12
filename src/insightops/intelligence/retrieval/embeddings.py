"""In-process ONNX Runtime embedding and cross-encoder reranking protocols and providers."""

from collections.abc import Sequence
from typing import Protocol, Self, runtime_checkable

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pydantic import BaseModel, ConfigDict, model_validator

DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DENSE_DIMENSION = 384
DEFAULT_SPARSE_MODEL = "Qdrant/bm25"
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class SparseVectorData(BaseModel):
    """Sparse lexical vector representation compatible with Qdrant sparse indices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    indices: tuple[int, ...]
    values: tuple[float, ...]

    @model_validator(mode="after")
    def _validate_alignment(self) -> Self:
        if len(self.indices) != len(self.values):
            raise ValueError("SparseVectorData indices and values must have identical lengths")
        return self


@runtime_checkable
class DenseEmbedder(Protocol):
    """Protocol for dense vector embedding backends."""

    @property
    def model_name(self) -> str:
        """Return the dense model identifier."""
        ...

    @property
    def dimension(self) -> int:
        """Return dense vector dimensionality."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks into dense float vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query into a dense float vector."""
        ...


@runtime_checkable
class SparseEmbedder(Protocol):
    """Protocol for sparse lexical embedding backends (e.g. BM25)."""

    @property
    def model_name(self) -> str:
        """Return the sparse model identifier."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        """Embed document chunks into sparse vectors."""
        ...

    def embed_query(self, query: str) -> SparseVectorData:
        """Embed a search query into a sparse vector."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Protocol for cross-encoder relevance rerankers."""

    @property
    def model_name(self) -> str:
        """Return the reranker model identifier."""
        ...

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return relevance scores aligned 1-to-1 with `documents`."""
        ...


class FastEmbedDenseEmbedder:
    """Lazy ONNX Runtime dense embedder backed by fastembed (no PyTorch dependency)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_DENSE_MODEL,
        dimension: int = DEFAULT_DENSE_DIMENSION,
        threads: int = 2,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._threads = threads
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def load(self) -> TextEmbedding:
        """Load and cache the ONNX dense embedding model."""
        if self._model is None:
            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=self._threads,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts into dense vectors."""
        if not texts:
            return []
        model = self.load()
        return [[float(val) for val in vec.tolist()] for vec in model.embed(list(texts))]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a dense vector."""
        model = self.load()
        vec = next(iter(model.query_embed(query)))
        return [float(val) for val in vec.tolist()]


class FastEmbedSparseEmbedder:
    """Lazy BM25 sparse embedder backed by fastembed."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_SPARSE_MODEL,
        threads: int = 2,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._threads = threads
        self._cache_dir = cache_dir
        self._model: SparseTextEmbedding | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def load(self) -> SparseTextEmbedding:
        """Load and cache the sparse embedding model."""
        if self._model is None:
            self._model = SparseTextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=self._threads,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        """Embed document texts into sparse BM25 vectors."""
        if not texts:
            return []
        model = self.load()
        return [
            SparseVectorData(
                indices=tuple(int(i) for i in emb.indices.tolist()),
                values=tuple(float(v) for v in emb.values.tolist()),
            )
            for emb in model.embed(list(texts))
        ]

    def embed_query(self, query: str) -> SparseVectorData:
        """Embed a single query string into a sparse BM25 vector."""
        model = self.load()
        emb = next(iter(model.query_embed(query)))
        return SparseVectorData(
            indices=tuple(int(i) for i in emb.indices.tolist()),
            values=tuple(float(v) for v in emb.values.tolist()),
        )


class FastEmbedReranker:
    """Lazy ONNX Runtime cross-encoder reranker backed by fastembed."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        threads: int = 2,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._threads = threads
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def load(self) -> TextCrossEncoder:
        """Load and cache the ONNX cross-encoder reranker."""
        if self._model is None:
            self._model = TextCrossEncoder(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=self._threads,
            )
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Compute cross-encoder relevance scores for `(query, document)` pairs."""
        if not documents:
            return []
        model = self.load()
        return [float(score) for score in model.rerank(query, list(documents))]
