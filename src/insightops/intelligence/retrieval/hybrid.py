"""Async Qdrant hybrid retriever with native RRF fusion, strict filters, and reranking."""

import asyncio
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient, models

from insightops.core.config import Settings
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.domain.ingestion import DocumentChunk
from insightops.intelligence.retrieval.embeddings import (
    DenseEmbedder,
    FastEmbedDenseEmbedder,
    FastEmbedReranker,
    FastEmbedSparseEmbedder,
    Reranker,
    SparseEmbedder,
)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class RetrievalFilter(BaseModel):
    """Strict metadata filter translated deterministically to Qdrant payload conditions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID | None = None
    document_ids: tuple[UUID, ...] | None = None
    entity_id: UUID | None = None
    entity_ids: tuple[UUID, ...] | None = None
    source_type: EvidenceSourceType | None = None
    source_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    is_table: bool | None = None


class RetrievedChunk(BaseModel):
    """Ranked retrieval hit hydrated with a validated EvidenceRef citation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: UUID
    text: str = Field(min_length=1)
    rrf_score: float
    rerank_score: float | None = None
    evidence_ref: EvidenceRef
    metadata: dict[str, Any] = Field(default_factory=dict)


def build_qdrant_filter(filters: RetrievalFilter | None) -> models.Filter | None:
    """Translate a typed RetrievalFilter into a strict Qdrant Filter (`must` clauses)."""
    if filters is None:
        return None

    conditions: list[models.Condition] = []
    if filters.document_id is not None:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=str(filters.document_id)),
            )
        )
    if filters.document_ids:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=[str(doc_id) for doc_id in filters.document_ids]),
            )
        )
    if filters.entity_id is not None:
        conditions.append(
            models.FieldCondition(
                key="entity_ids",
                match=models.MatchValue(value=str(filters.entity_id)),
            )
        )
    if filters.entity_ids:
        conditions.append(
            models.FieldCondition(
                key="entity_ids",
                match=models.MatchAny(any=[str(ent_id) for ent_id in filters.entity_ids]),
            )
        )
    if filters.source_type is not None:
        conditions.append(
            models.FieldCondition(
                key="source_type",
                match=models.MatchValue(value=filters.source_type.value),
            )
        )
    if filters.source_id is not None:
        conditions.append(
            models.FieldCondition(
                key="source_id",
                match=models.MatchValue(value=filters.source_id),
            )
        )
    if filters.page_number is not None:
        conditions.append(
            models.FieldCondition(
                key="page_number",
                match=models.MatchValue(value=filters.page_number),
            )
        )
    if filters.is_table is not None:
        conditions.append(
            models.FieldCondition(
                key="is_table",
                match=models.MatchValue(value=filters.is_table),
            )
        )

    if not conditions:
        return None
    return models.Filter(must=conditions)


def _hydrate_point(point: models.ScoredPoint) -> RetrievedChunk:
    payload = dict(point.payload or {})
    text = str(payload["text"])
    evidence_ref = EvidenceRef(
        source_type=EvidenceSourceType(str(payload["source_type"])),
        source_id=str(payload["source_id"]),
        content_hash=str(payload["content_hash"]),
        page_number=int(payload["page_number"]),
        char_start=int(payload["char_start"]),
        char_end=int(payload["char_end"]),
        excerpt=text[:4000],
    )
    reserved_keys = {
        "chunk_id",
        "document_id",
        "source_id",
        "source_type",
        "content_hash",
        "page_number",
        "char_start",
        "char_end",
        "text",
    }
    extra_meta = {k: v for k, v in payload.items() if k not in reserved_keys}
    return RetrievedChunk(
        chunk_id=str(payload["chunk_id"]),
        document_id=UUID(str(payload["document_id"])),
        text=text,
        rrf_score=float(point.score),
        rerank_score=None,
        evidence_ref=evidence_ref,
        metadata=extra_meta,
    )


class HybridRetriever:
    """Async Qdrant hybrid dense+sparse retriever with RRF fusion and cross-encoder reranking."""

    def __init__(
        self,
        *,
        client: AsyncQdrantClient,
        collection_name: str,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        reranker: Reranker | None = None,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._reranker = reranker

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        collection_suffix: str = "chunks",
        dense_embedder: DenseEmbedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        reranker: Reranker | None = None,
        enable_reranker: bool = True,
    ) -> "HybridRetriever":
        """Construct a HybridRetriever wired to configured Qdrant URL and collection prefix."""
        api_key = (
            settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key is not None
            else None
        )
        client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=int(max(10.0, settings.readiness_probe_timeout_seconds * 5)),
        )
        collection_name = f"{settings.qdrant_collection_prefix}_{collection_suffix}"
        active_reranker = reranker
        if active_reranker is None and enable_reranker:
            active_reranker = FastEmbedReranker()
        return cls(
            client=client,
            collection_name=collection_name,
            dense_embedder=dense_embedder or FastEmbedDenseEmbedder(),
            sparse_embedder=sparse_embedder or FastEmbedSparseEmbedder(),
            reranker=active_reranker,
        )

    @property
    def collection_name(self) -> str:
        """Return the active Qdrant collection name."""
        return self._collection_name

    async def ensure_collection(self) -> None:
        """Create the hybrid dense+sparse Qdrant collection and payload indexes if missing."""
        exists = await self._client.collection_exists(self._collection_name)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self._dense.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            keyword_fields = ("document_id", "entity_ids", "source_type", "source_id")
            for field_name in keyword_fields:
                await self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="page_number",
                field_schema=models.PayloadSchemaType.INTEGER,
            )
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="is_table",
                field_schema=models.PayloadSchemaType.BOOL,
            )

    async def delete_collection(self) -> None:
        """Delete the Qdrant collection if it exists."""
        if await self._client.collection_exists(self._collection_name):
            await self._client.delete_collection(self._collection_name)

    async def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        source_id: str,
        entity_ids: Sequence[UUID] = (),
        extra_payload: dict[str, Any] | None = None,
    ) -> int:
        """Embed and idempotently upsert DocumentChunks into the hybrid Qdrant collection."""
        if not chunks:
            return 0

        await self.ensure_collection()
        texts = [chunk.text for chunk in chunks]
        dense_vectors, sparse_vectors = await asyncio.gather(
            asyncio.to_thread(self._dense.embed_documents, texts),
            asyncio.to_thread(self._sparse.embed_documents, texts),
        )

        entity_id_strings = [str(eid) for eid in entity_ids]
        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            payload: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "document_id": str(chunk.document_id),
                "source_id": source_id,
                "source_type": EvidenceSourceType.DOCUMENT.value,
                "content_hash": chunk.content_hash,
                "page_number": chunk.page_number,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "chunk_index": chunk.chunk_index,
                "section_heading": chunk.section_heading,
                "is_table": chunk.is_table,
                "entity_ids": entity_id_strings,
                "text": chunk.text,
            }
            if chunk.metadata:
                payload.update(chunk.metadata)
            if extra_payload:
                payload.update(extra_payload)

            points.append(
                models.PointStruct(
                    id=str(chunk.id),
                    vector={
                        DENSE_VECTOR_NAME: dense_vec,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=list(sparse_vec.indices),
                            values=list(sparse_vec.values),
                        ),
                    },
                    payload=payload,
                )
            )

        await self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        prefetch_limit: int = 20,
        filters: RetrievalFilter | None = None,
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        """Run hybrid dense+sparse RRF retrieval, optional reranking, and EvidenceRef hydration."""
        stripped_query = query.strip()
        if not stripped_query or top_k <= 0:
            return []

        qdrant_filter = build_qdrant_filter(filters)
        dense_query, sparse_query = await asyncio.gather(
            asyncio.to_thread(self._dense.embed_query, stripped_query),
            asyncio.to_thread(self._sparse.embed_query, stripped_query),
        )

        candidate_limit = (
            max(prefetch_limit, top_k) if (rerank and self._reranker is not None) else top_k
        )
        prefetch = [
            models.Prefetch(
                query=dense_query,
                using=DENSE_VECTOR_NAME,
                limit=max(prefetch_limit, top_k),
                filter=qdrant_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=list(sparse_query.indices),
                    values=list(sparse_query.values),
                ),
                using=SPARSE_VECTOR_NAME,
                limit=max(prefetch_limit, top_k),
                filter=qdrant_filter,
            ),
        ]

        response = await self._client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=qdrant_filter,
            limit=candidate_limit,
            with_payload=True,
        )

        candidates = [_hydrate_point(point) for point in response.points]
        if not candidates:
            return []

        if rerank and self._reranker is not None:
            scores = await asyncio.to_thread(
                self._reranker.score,
                stripped_query,
                [item.text for item in candidates],
            )
            reranked = [
                item.model_copy(update={"rerank_score": float(score)})
                for item, score in zip(candidates, scores, strict=True)
            ]
            reranked.sort(
                key=lambda item: (
                    -(item.rerank_score if item.rerank_score is not None else float("-inf")),
                    -item.rrf_score,
                )
            )
            return reranked[:top_k]

        return candidates[:top_k]

    async def close(self) -> None:
        """Close the underlying async Qdrant HTTP/gRPC client."""
        await self._client.close()
