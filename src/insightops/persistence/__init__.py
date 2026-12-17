"""PostgreSQL async persistence engine, ORM models, and repositories."""

from insightops.persistence.database import DatabaseManager
from insightops.persistence.ingestion_repository import IngestionRepository
from insightops.persistence.investigation_repository import InvestigationRepository
from insightops.persistence.models import (
    AuditLogRecord,
    Base,
    DocumentChunkRecord,
    EntityAliasRecord,
    EntityRecord,
    IngestionJobRecord,
    InvestigationRecord,
    KGEdgeRecord,
    KGNodeRecord,
    SourceDocumentRecord,
)
from insightops.persistence.repositories import EntityRepository, KnowledgeGraphRepository

__all__ = [
    "AuditLogRecord",
    "Base",
    "DatabaseManager",
    "DocumentChunkRecord",
    "EntityAliasRecord",
    "EntityRecord",
    "EntityRepository",
    "IngestionJobRecord",
    "IngestionRepository",
    "InvestigationRecord",
    "InvestigationRepository",
    "KGEdgeRecord",
    "KGNodeRecord",
    "KnowledgeGraphRepository",
    "SourceDocumentRecord",
]
