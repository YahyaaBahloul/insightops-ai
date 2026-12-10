"""Repository classes for entity/alias resolution and Knowledge Graph persistence."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import Float, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from insightops.domain.entities import (
    AliasMatchMethod,
    Entity,
    EntityAlias,
    EntityResolutionResult,
    EntityType,
    normalize_entity_name,
)
from insightops.domain.evidence import EvidenceRef
from insightops.domain.knowledge_graph import KGEdge, KGNode
from insightops.persistence.models import (
    EntityAliasRecord,
    EntityRecord,
    KGEdgeRecord,
    KGNodeRecord,
)


def _record_to_entity(record: EntityRecord) -> Entity:
    return Entity(
        id=record.id,
        entity_type=EntityType(record.entity_type),
        canonical_name=record.canonical_name,
        description=record.description,
        attributes=dict(record.attributes),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _record_to_alias(record: EntityAliasRecord) -> EntityAlias:
    return EntityAlias(
        id=record.id,
        entity_id=record.entity_id,
        alias=record.alias,
        match_method=AliasMatchMethod(record.match_method),
        confidence=record.confidence,
        created_at=record.created_at,
    )


def _record_to_node(record: KGNodeRecord) -> KGNode:
    return KGNode(
        id=record.id,
        entity_id=record.entity_id,
        node_type=EntityType(record.node_type),
        label=record.label,
        properties=dict(record.properties),
        valid_from=record.valid_from,
        valid_to=record.valid_to,
        evidence=tuple(EvidenceRef.model_validate(item) for item in record.evidence),
        created_at=record.created_at,
    )


def _record_to_edge(record: KGEdgeRecord) -> KGEdge:
    return KGEdge(
        id=record.id,
        source_node_id=record.source_node_id,
        target_node_id=record.target_node_id,
        relation_type=record.relation_type,
        weight=record.weight,
        properties=dict(record.properties),
        valid_from=record.valid_from,
        valid_to=record.valid_to,
        evidence=tuple(EvidenceRef.model_validate(item) for item in record.evidence),
        created_at=record.created_at,
    )


class EntityRepository:
    """Async repository for canonical entities, aliases, and pg_trgm resolution."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_entity(self, entity: Entity) -> Entity:
        """Persist a canonical Entity and return the stored domain model."""
        record = EntityRecord(
            id=entity.id,
            entity_type=entity.entity_type.value,
            canonical_name=entity.canonical_name,
            normalized_name=normalize_entity_name(entity.canonical_name),
            description=entity.description,
            attributes=dict(entity.attributes),
            created_at=entity.created_at,
            updated_at=entity.updated_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_entity(record)

    async def get_entity(self, entity_id: UUID) -> Entity | None:
        """Fetch an Entity by its canonical UUID."""
        stmt = select(EntityRecord).where(EntityRecord.id == entity_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_entity(record) if record is not None else None

    async def add_alias(self, alias: EntityAlias) -> EntityAlias:
        """Register an EntityAlias for an existing canonical entity."""
        record = EntityAliasRecord(
            id=alias.id,
            entity_id=alias.entity_id,
            alias=alias.alias,
            normalized_alias=normalize_entity_name(alias.alias),
            match_method=alias.match_method.value,
            confidence=alias.confidence,
            created_at=alias.created_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_alias(record)

    async def list_aliases(self, entity_id: UUID) -> list[EntityAlias]:
        """List all registered aliases for an entity."""
        stmt = (
            select(EntityAliasRecord)
            .where(EntityAliasRecord.entity_id == entity_id)
            .order_by(EntityAliasRecord.created_at.asc())
        )
        records = (await self._session.execute(stmt)).scalars().all()
        return [_record_to_alias(record) for record in records]

    async def resolve_entity(
        self,
        query: str,
        *,
        entity_type: EntityType | None = None,
        min_similarity: float = 0.35,
        limit: int = 5,
    ) -> list[EntityResolutionResult]:
        """Resolve a surface string via exact canonical, normalized alias, and pg_trgm fallback."""
        normalized_query = normalize_entity_name(query)
        if not normalized_query or limit <= 0:
            return []

        best_by_entity: dict[UUID, EntityResolutionResult] = {}

        # Tier 1: exact normalized canonical name match
        canonical_stmt = select(EntityRecord).where(
            EntityRecord.normalized_name == normalized_query
        )
        if entity_type is not None:
            canonical_stmt = canonical_stmt.where(EntityRecord.entity_type == entity_type.value)
        for entity_rec in (await self._session.execute(canonical_stmt)).scalars().all():
            entity = _record_to_entity(entity_rec)
            best_by_entity[entity.id] = EntityResolutionResult(
                entity=entity,
                matched_alias=entity.canonical_name,
                match_method=AliasMatchMethod.EXACT,
                confidence=1.0,
            )

        # Tier 2: exact normalized alias match
        alias_stmt = (
            select(EntityRecord, EntityAliasRecord)
            .join(EntityAliasRecord, EntityAliasRecord.entity_id == EntityRecord.id)
            .where(EntityAliasRecord.normalized_alias == normalized_query)
        )
        if entity_type is not None:
            alias_stmt = alias_stmt.where(EntityRecord.entity_type == entity_type.value)
        for entity_rec, alias_rec in (await self._session.execute(alias_stmt)).all():
            entity = _record_to_entity(entity_rec)
            candidate = EntityResolutionResult(
                entity=entity,
                matched_alias=alias_rec.alias,
                match_method=AliasMatchMethod.NORMALIZED,
                confidence=float(alias_rec.confidence),
            )
            existing = best_by_entity.get(entity.id)
            if existing is None or (
                existing.match_method != AliasMatchMethod.EXACT
                and candidate.confidence > existing.confidence
            ):
                best_by_entity[entity.id] = candidate

        # Tier 3: pg_trgm similarity fallback across aliases
        similarity_expr = func.similarity(EntityAliasRecord.alias, query, type_=Float)
        trigram_stmt = (
            select(EntityRecord, EntityAliasRecord, similarity_expr.label("sim_score"))
            .join(EntityAliasRecord, EntityAliasRecord.entity_id == EntityRecord.id)
            .where(similarity_expr >= min_similarity)
            .order_by(similarity_expr.desc())
            .limit(limit * 3)
        )
        if entity_type is not None:
            trigram_stmt = trigram_stmt.where(EntityRecord.entity_type == entity_type.value)

        for entity_rec, alias_rec, sim_score in (await self._session.execute(trigram_stmt)).all():
            entity = _record_to_entity(entity_rec)
            score = min(1.0, max(0.0, float(sim_score)))
            candidate = EntityResolutionResult(
                entity=entity,
                matched_alias=alias_rec.alias,
                match_method=AliasMatchMethod.TRIGRAM,
                confidence=round(score, 6),
            )
            existing = best_by_entity.get(entity.id)
            if existing is None or (
                existing.match_method == AliasMatchMethod.TRIGRAM
                and candidate.confidence > existing.confidence
            ):
                best_by_entity[entity.id] = candidate

        ranked = sorted(
            best_by_entity.values(),
            key=lambda item: (-item.confidence, item.entity.canonical_name),
        )
        return ranked[:limit]


class KnowledgeGraphRepository:
    """Async repository for Knowledge Graph nodes and edges."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_node(self, node: KGNode) -> KGNode:
        """Persist a KGNode and return the stored domain model."""
        record = KGNodeRecord(
            id=node.id,
            entity_id=node.entity_id,
            node_type=node.node_type.value,
            label=node.label,
            properties=dict(node.properties),
            valid_from=node.valid_from,
            valid_to=node.valid_to,
            evidence=[ref.model_dump(mode="json") for ref in node.evidence],
            created_at=node.created_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_node(record)

    async def get_node(self, node_id: UUID) -> KGNode | None:
        """Fetch a KGNode by UUID."""
        stmt = select(KGNodeRecord).where(KGNodeRecord.id == node_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_node(record) if record is not None else None

    async def list_nodes(
        self,
        *,
        node_type: EntityType | None = None,
        as_of: datetime | None = None,
    ) -> list[KGNode]:
        """List KGNodes optionally filtered by type and point-in-time validity."""
        stmt = select(KGNodeRecord)
        if node_type is not None:
            stmt = stmt.where(KGNodeRecord.node_type == node_type.value)
        if as_of is not None:
            stmt = stmt.where(
                or_(KGNodeRecord.valid_from.is_(None), KGNodeRecord.valid_from <= as_of),
                or_(KGNodeRecord.valid_to.is_(None), KGNodeRecord.valid_to >= as_of),
            )
        stmt = stmt.order_by(KGNodeRecord.created_at.asc())
        records = (await self._session.execute(stmt)).scalars().all()
        return [_record_to_node(record) for record in records]

    async def create_edge(self, edge: KGEdge) -> KGEdge:
        """Persist a KGEdge and return the stored domain model."""
        record = KGEdgeRecord(
            id=edge.id,
            source_node_id=edge.source_node_id,
            target_node_id=edge.target_node_id,
            relation_type=edge.relation_type,
            weight=edge.weight,
            properties=dict(edge.properties),
            valid_from=edge.valid_from,
            valid_to=edge.valid_to,
            evidence=[ref.model_dump(mode="json") for ref in edge.evidence],
            created_at=edge.created_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_edge(record)

    async def get_edge(self, edge_id: UUID) -> KGEdge | None:
        """Fetch a KGEdge by UUID."""
        stmt = select(KGEdgeRecord).where(KGEdgeRecord.id == edge_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_edge(record) if record is not None else None

    async def get_edges_for_node(
        self,
        node_id: UUID,
        *,
        direction: Literal["outgoing", "incoming", "both"] = "both",
        relation_type: str | None = None,
        as_of: datetime | None = None,
    ) -> list[KGEdge]:
        """Retrieve edges incident to a node filtered by direction, relation, and time."""
        stmt = select(KGEdgeRecord)
        if direction == "outgoing":
            stmt = stmt.where(KGEdgeRecord.source_node_id == node_id)
        elif direction == "incoming":
            stmt = stmt.where(KGEdgeRecord.target_node_id == node_id)
        else:
            stmt = stmt.where(
                or_(
                    KGEdgeRecord.source_node_id == node_id,
                    KGEdgeRecord.target_node_id == node_id,
                )
            )

        if relation_type is not None:
            stmt = stmt.where(KGEdgeRecord.relation_type == relation_type)
        if as_of is not None:
            stmt = stmt.where(
                or_(KGEdgeRecord.valid_from.is_(None), KGEdgeRecord.valid_from <= as_of),
                or_(KGEdgeRecord.valid_to.is_(None), KGEdgeRecord.valid_to >= as_of),
            )
        stmt = stmt.order_by(KGEdgeRecord.created_at.asc())
        records = (await self._session.execute(stmt)).scalars().all()
        return [_record_to_edge(record) for record in records]
