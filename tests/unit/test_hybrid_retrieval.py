"""Unit tests for retrieval filters, sparse vector contracts, and HybridRetriever logic."""

from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError
from qdrant_client import models

from insightops.domain.evidence import EvidenceSourceType
from insightops.domain.ingestion import DocumentChunk, chunk_id_to_uuid, compute_chunk_id
from insightops.intelligence.retrieval import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    HybridRetriever,
    RetrievalFilter,
    SparseVectorData,
    build_qdrant_filter,
)


class _FakeDenseEmbedder:
    @property
    def model_name(self) -> str:
        return "fake-dense"

    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.25, 0.5, 0.75, 1.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.25, 0.5, 0.75, 1.0]


class _FakeSparseEmbedder:
    @property
    def model_name(self) -> str:
        return "fake-bm25"

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        return [SparseVectorData(indices=(1, 7), values=(0.8, 1.2)) for _ in texts]

    def embed_query(self, query: str) -> SparseVectorData:
        return SparseVectorData(indices=(1, 7), values=(1.0, 1.0))


class _FakeReranker:
    @property
    def model_name(self) -> str:
        return "fake-reranker"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [10.0 if "freight" in doc.lower() else 1.0 for doc in documents]


def test_sparse_vector_validation() -> None:
    """SparseVectorData rejects mismatched indices/values lengths."""
    vec = SparseVectorData(indices=(1, 2), values=(0.5, 0.7))
    assert vec.indices == (1, 2)

    with pytest.raises(ValidationError):
        SparseVectorData(indices=(1, 2), values=(0.5,))


def test_build_qdrant_filter_constructs_strict_must_conditions() -> None:
    """build_qdrant_filter translates all supported RetrievalFilter fields cleanly."""
    assert build_qdrant_filter(None) is None
    assert build_qdrant_filter(RetrievalFilter()) is None

    doc_id = uuid4()
    doc_ids = (uuid4(), uuid4())
    ent_id = uuid4()
    ent_ids = (uuid4(), uuid4())

    q_filter = build_qdrant_filter(
        RetrievalFilter(
            document_id=doc_id,
            document_ids=doc_ids,
            entity_id=ent_id,
            entity_ids=ent_ids,
            source_type=EvidenceSourceType.DOCUMENT,
            source_id="doc:q3.pdf",
            page_number=2,
            is_table=True,
        )
    )
    assert q_filter is not None
    assert isinstance(q_filter.must, list)
    assert len(q_filter.must) == 8

    keys = [cond.key for cond in q_filter.must if isinstance(cond, models.FieldCondition)]
    assert keys == [
        "document_id",
        "document_id",
        "entity_ids",
        "entity_ids",
        "source_type",
        "source_id",
        "page_number",
        "is_table",
    ]


async def test_hybrid_retriever_index_search_rerank_and_hydrate_evidence_ref() -> None:
    """HybridRetriever creates hybrid schema, uses native RRF, reranks, and hydrates EvidenceRef."""
    fake_client = SimpleNamespace(
        collection_exists=AsyncMock(return_value=False),
        create_collection=AsyncMock(),
        create_payload_index=AsyncMock(),
        delete_collection=AsyncMock(),
        upsert=AsyncMock(),
        query_points=AsyncMock(),
        close=AsyncMock(),
    )

    retriever = HybridRetriever(
        client=fake_client,  # type: ignore[arg-type]
        collection_name="test_insightops_unit",
        dense_embedder=_FakeDenseEmbedder(),
        sparse_embedder=_FakeSparseEmbedder(),
        reranker=_FakeReranker(),
    )

    doc_id = uuid4()
    ent_id = uuid4()
    doc_hash = "c" * 64
    text_a = "General corporate overview paragraph."
    text_b = "Freight surcharge caused EMEA gross margin drop."

    cid_a = compute_chunk_id(doc_hash, 1, 0, len(text_a))
    cid_b = compute_chunk_id(doc_hash, 1, 50, 50 + len(text_b))
    chunk_a = DocumentChunk(
        id=chunk_id_to_uuid(cid_a),
        document_id=doc_id,
        chunk_id=cid_a,
        chunk_index=0,
        page_number=1,
        char_start=0,
        char_end=len(text_a),
        text=text_a,
        content_hash=doc_hash,
    )
    chunk_b = DocumentChunk(
        id=chunk_id_to_uuid(cid_b),
        document_id=doc_id,
        chunk_id=cid_b,
        chunk_index=1,
        page_number=1,
        char_start=50,
        char_end=50 + len(text_b),
        text=text_b,
        content_hash=doc_hash,
    )

    assert await retriever.index_chunks([], source_id="doc:empty") == 0
    indexed = await retriever.index_chunks(
        [chunk_a, chunk_b],
        source_id="doc:q3.pdf",
        entity_ids=[ent_id],
    )
    assert indexed == 2
    fake_client.create_collection.assert_awaited_once()
    fake_client.upsert.assert_awaited_once()
    upsert_kwargs = fake_client.upsert.await_args.kwargs
    points = upsert_kwargs["points"]
    assert [p.id for p in points] == [str(chunk_a.id), str(chunk_b.id)]
    assert DENSE_VECTOR_NAME in points[0].vector
    assert SPARSE_VECTOR_NAME in points[0].vector

    # Mock RRF response returning chunk_a ahead of chunk_b; reranker should flip chunk_b to #1
    fake_client.query_points.return_value = SimpleNamespace(
        points=[
            models.ScoredPoint(
                id=str(chunk_a.id),
                version=1,
                score=0.9,
                payload={
                    "chunk_id": chunk_a.chunk_id,
                    "document_id": str(doc_id),
                    "source_id": "doc:q3.pdf",
                    "source_type": "document",
                    "content_hash": doc_hash,
                    "page_number": 1,
                    "char_start": chunk_a.char_start,
                    "char_end": chunk_a.char_end,
                    "text": chunk_a.text,
                },
            ),
            models.ScoredPoint(
                id=str(chunk_b.id),
                version=1,
                score=0.7,
                payload={
                    "chunk_id": chunk_b.chunk_id,
                    "document_id": str(doc_id),
                    "source_id": "doc:q3.pdf",
                    "source_type": "document",
                    "content_hash": doc_hash,
                    "page_number": 1,
                    "char_start": chunk_b.char_start,
                    "char_end": chunk_b.char_end,
                    "text": chunk_b.text,
                },
            ),
        ]
    )

    hits = await retriever.search(
        "Why did freight impact margin?",
        top_k=2,
        filters=RetrievalFilter(document_id=doc_id, entity_id=ent_id),
        rerank=True,
    )
    assert len(hits) == 2
    assert hits[0].chunk_id == chunk_b.chunk_id
    assert hits[0].rerank_score == 10.0
    assert hits[0].evidence_ref.source_type == EvidenceSourceType.DOCUMENT
    assert hits[0].evidence_ref.char_start == chunk_b.char_start
    assert hits[0].evidence_ref.char_end == chunk_b.char_end

    # Verify native RRF query shape
    query_kwargs = fake_client.query_points.await_args.kwargs
    assert isinstance(query_kwargs["query"], models.FusionQuery)
    assert query_kwargs["query"].fusion == models.Fusion.RRF
    assert len(query_kwargs["prefetch"]) == 2
    assert query_kwargs["query_filter"] is not None

    # Without reranking, preserves RRF order
    hits_no_rerank = await retriever.search("freight", top_k=1, rerank=False)
    assert len(hits_no_rerank) == 1
    assert hits_no_rerank[0].chunk_id == chunk_a.chunk_id
    assert hits_no_rerank[0].rerank_score is None

    # Blank query returns []
    assert await retriever.search("   ") == []
    await retriever.close()
    fake_client.close.assert_awaited_once()
