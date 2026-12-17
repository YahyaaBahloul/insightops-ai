"""Safe hybrid document search tool bound to exact page and character-span EvidenceRefs."""

from pydantic import BaseModel, ConfigDict, Field

from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.retrieval import HybridRetriever, RetrievalFilter, RetrievedChunk


class DocumentSearchResult(BaseModel):
    """Ranked document excerpts hydrated with exact page/char-span EvidenceRefs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1)
    hits: tuple[RetrievedChunk, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()


class DocumentSearchTool:
    """Wraps Milestone 3's HybridRetriever with strict metadata filtering and EvidenceRef output."""

    name: str = "document_search"
    description: str = (
        "Search ingested PDF/DOCX policy decrees, contracts, and memos using hybrid dense+sparse "
        "RRF and cross-encoder reranking; returns excerpts with exact page/character offsets."
    )

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: RetrievalFilter | None = None,
        rerank: bool = True,
    ) -> DocumentSearchResult:
        """Run hybrid retrieval and return hits paired with their validated EvidenceRefs."""
        hits = await self._retriever.search(
            query,
            top_k=top_k,
            filters=filters,
            rerank=rerank,
        )
        return DocumentSearchResult(
            query=query,
            hits=tuple(hits),
            evidence_refs=tuple(hit.evidence_ref for hit in hits),
        )
