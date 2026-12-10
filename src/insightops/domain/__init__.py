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
from insightops.domain.knowledge_graph import KGEdge, KGNode

__all__ = [
    "AliasMatchMethod",
    "Claim",
    "ContradictionWitness",
    "Entity",
    "EntityAlias",
    "EntityResolutionResult",
    "EntityType",
    "EpistemicStatus",
    "EvidenceRef",
    "EvidenceSourceType",
    "Hypothesis",
    "KGEdge",
    "KGNode",
    "normalize_entity_name",
]
