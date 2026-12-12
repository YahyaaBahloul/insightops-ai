"""Canonical, framework-agnostic domain models for InsightOps AI."""

from insightops.domain.entities import (
    AliasMatchMethod,
    Entity,
    EntityAlias,
    EntityResolutionResult,
    EntityType,
    normalize_entity_name,
)
from insightops.domain.epistemic import (
    Claim,
    ContradictionWitness,
    EpistemicStatus,
    Hypothesis,
)
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.domain.ingestion import (
    DocumentChunk,
    IngestionJob,
    IngestionJobStatus,
    ParserTier,
    SourceDocument,
    SourceKind,
    chunk_id_to_uuid,
    compute_chunk_id,
)
from insightops.domain.knowledge_graph import KGEdge, KGNode

__all__ = [
    "AliasMatchMethod",
    "Claim",
    "ContradictionWitness",
    "DocumentChunk",
    "Entity",
    "EntityAlias",
    "EntityResolutionResult",
    "EntityType",
    "EpistemicStatus",
    "EvidenceRef",
    "EvidenceSourceType",
    "Hypothesis",
    "IngestionJob",
    "IngestionJobStatus",
    "KGEdge",
    "KGNode",
    "ParserTier",
    "SourceDocument",
    "SourceKind",
    "chunk_id_to_uuid",
    "compute_chunk_id",
    "normalize_entity_name",
]
