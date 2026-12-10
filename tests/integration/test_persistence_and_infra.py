"""Integration tests against live PostgreSQL, Alembic, read-only role, and Qdrant."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, text
from sqlalchemy.exc import DBAPIError

from insightops.core.config import Settings
from insightops.domain import (
    AliasMatchMethod,
    Entity,
    EntityAlias,
    EntityType,
    EvidenceRef,
    EvidenceSourceType,
    KGEdge,
    KGNode,
)
from insightops.persistence import (
    DatabaseManager,
    EntityAliasRecord,
    EntityRecord,
    EntityRepository,
    KGEdgeRecord,
    KGNodeRecord,
    KnowledgeGraphRepository,
)
from tests.integration.conftest import TEST_QDRANT_COLLECTION_PREFIX, build_alembic_env

pytestmark = pytest.mark.integration


def test_alembic_downgrade_and_upgrade_round_trip(integration_settings: Settings) -> None:
    """Alembic downgrades cleanly to base and upgrades cleanly to head on insightops_test."""
    env = build_alembic_env(integration_settings)
    downgrade = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "base"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert downgrade.returncode == 0, downgrade.stderr

    upgrade = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert upgrade.returncode == 0, upgrade.stderr


async def test_readonly_role_enforces_select_only_and_statement_timeout(
    integration_settings: Settings,
) -> None:
    """insightops_ro role allows SELECT, blocks DML/DDL, and cancels >5s queries."""
    manager = DatabaseManager(integration_settings)
    try:
        async with manager.readonly_session() as ro_session:
            count_val = int(
                (await ro_session.execute(text("SELECT COUNT(*) FROM entities"))).scalar_one()
            )
            assert count_val >= 0

            with pytest.raises(DBAPIError):
                await ro_session.execute(
                    text(
                        "INSERT INTO entities "
                        "(id, entity_type, canonical_name, normalized_name, attributes, "
                        "created_at, updated_at) "
                        "VALUES (:id, 'product', 'Hack', 'hack', '{}'::jsonb, NOW(), NOW())"
                    ),
                    {"id": str(uuid4())},
                )
            await ro_session.rollback()

            with pytest.raises(DBAPIError):
                await ro_session.execute(text("CREATE TABLE ro_forbidden_test (id int)"))
            await ro_session.rollback()

            with pytest.raises(DBAPIError):
                await ro_session.execute(text("SELECT pg_sleep(6)"))
            await ro_session.rollback()
    finally:
        await manager.dispose()


async def test_entity_repository_exact_normalized_and_trigram_resolution(
    integration_settings: Settings,
) -> None:
    """EntityRepository resolves canonical names, normalized aliases, and pg_trgm matches."""
    manager = DatabaseManager(integration_settings)
    suffix = uuid4().hex[:8]
    acme = Entity(
        entity_type=EntityType.ORGANIZATION,
        canonical_name=f"Acme Logistics {suffix}",
        description="Regional carrier",
        attributes={"region": "NA"},
    )
    widget = Entity(
        entity_type=EntityType.PRODUCT,
        canonical_name=f"HyperWidget Pro {suffix}",
    )
    alias_acme = EntityAlias(
        entity_id=acme.id,
        alias=f"Acme Freight Corp {suffix}",
        match_method=AliasMatchMethod.MANUAL,
        confidence=0.9,
    )
    alias_widget = EntityAlias(
        entity_id=widget.id,
        alias=f"Hyper-Widget Pro! {suffix}",
        match_method=AliasMatchMethod.NORMALIZED,
        confidence=0.88,
    )

    try:
        async with manager.session() as session:
            repo = EntityRepository(session)
            stored_acme = await repo.create_entity(acme)
            await repo.create_entity(widget)
            await repo.add_alias(alias_acme)
            await repo.add_alias(alias_widget)
            await session.commit()

            fetched = await repo.get_entity(acme.id)
            assert fetched is not None
            assert fetched.canonical_name == stored_acme.canonical_name

            aliases = await repo.list_aliases(acme.id)
            assert len(aliases) == 1
            assert aliases[0].alias == alias_acme.alias

            # Tier 1: exact canonical match
            exact_hits = await repo.resolve_entity(f"acme logistics {suffix}")
            assert len(exact_hits) >= 1
            assert exact_hits[0].entity.id == acme.id
            assert exact_hits[0].match_method == AliasMatchMethod.EXACT
            assert exact_hits[0].confidence == 1.0

            # Tier 2: normalized alias match
            norm_hits = await repo.resolve_entity(f"hyper widget pro {suffix}")
            assert len(norm_hits) >= 1
            assert norm_hits[0].entity.id == widget.id
            assert norm_hits[0].match_method == AliasMatchMethod.NORMALIZED

            # Tier 3: fuzzy pg_trgm fallback (misspelled query)
            fuzzy_hits = await repo.resolve_entity(
                f"Acme Freigt Corp {suffix}",
                entity_type=EntityType.ORGANIZATION,
                min_similarity=0.3,
            )
            assert len(fuzzy_hits) >= 1
            assert fuzzy_hits[0].entity.id == acme.id
            assert fuzzy_hits[0].match_method == AliasMatchMethod.TRIGRAM
            assert fuzzy_hits[0].confidence >= 0.3

            # Empty query returns []
            assert await repo.resolve_entity("   ") == []
    finally:
        async with manager.session() as cleanup:
            await cleanup.execute(
                delete(EntityAliasRecord).where(
                    EntityAliasRecord.entity_id.in_([acme.id, widget.id])
                )
            )
            await cleanup.execute(
                delete(EntityRecord).where(EntityRecord.id.in_([acme.id, widget.id]))
            )
            await cleanup.commit()
        await manager.dispose()


async def test_knowledge_graph_repository_round_trip_and_temporal_queries(
    integration_settings: Settings,
) -> None:
    """KnowledgeGraphRepository persists nodes/edges with EvidenceRef and temporal filtering."""
    manager = DatabaseManager(integration_settings)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=30)
    t2 = t1 + timedelta(days=30)

    ev_sql = EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id="sql:freight_costs",
        content_hash="abcdef1234567890",
        row_digest="fedcba0987654321",
        excerpt="Freight surcharge = +14.2%",
    )
    node_src = KGNode(
        node_type=EntityType.EVENT,
        label=f"Port Congestion {uuid4().hex[:6]}",
        valid_from=t0,
        valid_to=t1,
        evidence=(ev_sql,),
    )
    node_dst = KGNode(
        node_type=EntityType.METRIC,
        label=f"Gross Margin {uuid4().hex[:6]}",
        valid_from=t0,
        valid_to=t2,
    )
    edge = KGEdge(
        source_node_id=node_src.id,
        target_node_id=node_dst.id,
        relation_type="REDUCES",
        weight=0.85,
        properties={"impact_bps": -120},
        valid_from=t0,
        valid_to=t1,
        evidence=(ev_sql,),
    )

    try:
        async with manager.session() as session:
            repo = KnowledgeGraphRepository(session)
            await repo.create_node(node_src)
            await repo.create_node(node_dst)
            await repo.create_edge(edge)
            await session.commit()

            fetched_node = await repo.get_node(node_src.id)
            assert fetched_node is not None
            assert fetched_node.label == node_src.label
            assert fetched_node.evidence[0].row_digest == ev_sql.row_digest

            active_nodes = await repo.list_nodes(
                node_type=EntityType.EVENT,
                as_of=t0 + timedelta(days=10),
            )
            assert any(n.id == node_src.id for n in active_nodes)

            expired_nodes = await repo.list_nodes(
                node_type=EntityType.EVENT,
                as_of=t2,
            )
            assert all(n.id != node_src.id for n in expired_nodes)

            fetched_edge = await repo.get_edge(edge.id)
            assert fetched_edge is not None
            assert fetched_edge.properties["impact_bps"] == -120

            outgoing = await repo.get_edges_for_node(
                node_src.id,
                direction="outgoing",
                relation_type="REDUCES",
                as_of=t0 + timedelta(days=5),
            )
            assert [e.id for e in outgoing] == [edge.id]

            incoming = await repo.get_edges_for_node(node_dst.id, direction="incoming")
            assert [e.id for e in incoming] == [edge.id]

            both = await repo.get_edges_for_node(node_dst.id, direction="both")
            assert [e.id for e in both] == [edge.id]
    finally:
        async with manager.session() as cleanup:
            await cleanup.execute(delete(KGEdgeRecord).where(KGEdgeRecord.id == edge.id))
            await cleanup.execute(
                delete(KGNodeRecord).where(KGNodeRecord.id.in_([node_src.id, node_dst.id]))
            )
            await cleanup.commit()
        await manager.dispose()


async def test_qdrant_live_collection_upsert_and_search_round_trip(
    integration_settings: Settings,
) -> None:
    """Qdrant container supports collection creation, point upsert, and vector search."""
    assert integration_settings.qdrant_collection_prefix == TEST_QDRANT_COLLECTION_PREFIX
    collection_name = f"{integration_settings.qdrant_collection_prefix}_{uuid4().hex[:8]}"
    base_url = integration_settings.qdrant_url.rstrip("/")

    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        try:
            create_resp = await client.put(
                f"/collections/{collection_name}",
                json={"vectors": {"size": 4, "distance": "Cosine"}},
            )
            assert create_resp.status_code == 200
            assert create_resp.json()["result"] is True

            point_id = str(uuid4())
            upsert_resp = await client.put(
                f"/collections/{collection_name}/points?wait=true",
                json={
                    "points": [
                        {
                            "id": point_id,
                            "vector": [0.1, 0.2, 0.3, 0.4],
                            "payload": {"source_id": "doc:q3_memo", "chunk": 1},
                        }
                    ]
                },
            )
            assert upsert_resp.status_code == 200

            search_resp = await client.post(
                f"/collections/{collection_name}/points/search",
                json={"vector": [0.1, 0.2, 0.3, 0.4], "limit": 1, "with_payload": True},
            )
            assert search_resp.status_code == 200
            hits = search_resp.json()["result"]
            assert len(hits) == 1
            assert hits[0]["id"] == point_id
            assert hits[0]["payload"]["source_id"] == "doc:q3_memo"
        finally:
            await client.delete(f"/collections/{collection_name}")
