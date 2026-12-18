"""Isolated BenchmarkSeeder targeting exclusively insightops_test DB and bench_m6 Qdrant."""

import os
import subprocess
import sys
import tempfile
import textwrap
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pymupdf
from pydantic import SecretStr
from sqlalchemy import delete, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from evaluation.scenarios import BenchmarkScenario, PDFDocumentSeed
from insightops.core.config import AppEnvironment, LogFormat, Settings
from insightops.domain import EvidenceRef, EvidenceSourceType, KGEdge, KGNode, ParserTier
from insightops.ingestion import IngestionPipeline
from insightops.intelligence.retrieval import HybridRetriever
from insightops.persistence import (
    AuditLogRecord,
    DatabaseManager,
    DocumentChunkRecord,
    IngestionJobRecord,
    IngestionRepository,
    InvestigationRecord,
    KGEdgeRecord,
    KGNodeRecord,
    KnowledgeGraphRepository,
    SourceDocumentRecord,
)

BENCHMARK_DATABASE_NAME = "insightops_test"
BENCHMARK_QDRANT_PREFIX = "bench_m6"


def build_benchmark_settings(*, ollama_model: str | None = None) -> Settings:
    """Build Settings strictly isolated to insightops_test DB and bench_m6 Qdrant collection."""
    base = Settings(_env_file=None, app_env=AppEnvironment.TEST, log_format=LogFormat.JSON)
    rw_url = make_url(base.database_url.get_secret_value()).set(database=BENCHMARK_DATABASE_NAME)
    ro_url = make_url(base.database_readonly_url.get_secret_value()).set(
        database=BENCHMARK_DATABASE_NAME
    )
    updates: dict[str, Any] = {
        "database_url": SecretStr(rw_url.render_as_string(hide_password=False)),
        "database_readonly_url": SecretStr(ro_url.render_as_string(hide_password=False)),
        "qdrant_collection_prefix": BENCHMARK_QDRANT_PREFIX,
        "ollama_enable_thinking": False,
        "ollama_timeout_seconds": 240.0,
    }
    if ollama_model is not None:
        updates["ollama_model"] = ollama_model
    return base.model_copy(update=updates)


def assert_isolated_benchmark_db(settings: Settings) -> None:
    """Guardrail refusing any destructive reset unless pointed strictly at insightops_test."""
    rw_db = make_url(settings.database_url.get_secret_value()).database
    ro_db = make_url(settings.database_readonly_url.get_secret_value()).database
    if rw_db != BENCHMARK_DATABASE_NAME or ro_db != BENCHMARK_DATABASE_NAME:
        raise RuntimeError(
            f"Refusing to seed/reset non-test database (rw={rw_db!r}, ro={ro_db!r}); "
            f"must be {BENCHMARK_DATABASE_NAME!r}."
        )
    if not settings.qdrant_collection_prefix.startswith(BENCHMARK_QDRANT_PREFIX):
        raise RuntimeError(
            f"Refusing to reset non-benchmark Qdrant prefix: {settings.qdrant_collection_prefix!r}"
        )


async def ensure_benchmark_database(settings: Settings) -> None:
    """Provision insightops_test DB, insightops_ro read-only role, and Alembic head schema."""
    assert_isolated_benchmark_db(settings)
    test_rw_url = make_url(settings.database_url.get_secret_value())
    ro_url = make_url(settings.database_readonly_url.get_secret_value())
    owner_user = test_rw_url.username or "insightops"
    ro_user = ro_url.username or "insightops_ro"
    ro_password = ro_url.password or "insightops_ro_dev"

    admin_url = test_rw_url.set(database="postgres")
    admin_engine = create_async_engine(
        admin_url.render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with admin_engine.connect() as conn:
            role_exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_roles WHERE rolname = :rolname"),
                    {"rolname": ro_user},
                )
            ).scalar_one_or_none()
            if role_exists is None:
                await conn.execute(text(f"CREATE ROLE {ro_user} LOGIN PASSWORD '{ro_password}'"))
            await conn.execute(text(f"ALTER ROLE {ro_user} SET default_transaction_read_only = on"))
            await conn.execute(text(f"ALTER ROLE {ro_user} SET statement_timeout = '5s'"))

            db_exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :datname"),
                    {"datname": BENCHMARK_DATABASE_NAME},
                )
            ).scalar_one_or_none()
            if db_exists is None:
                await conn.execute(
                    text(f"CREATE DATABASE {BENCHMARK_DATABASE_NAME} OWNER {owner_user}")
                )
    finally:
        await admin_engine.dispose()

    test_engine = create_async_engine(
        test_rw_url.render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with test_engine.connect() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            await conn.execute(text("REVOKE CREATE ON SCHEMA public FROM PUBLIC"))
            await conn.execute(
                text(f"REVOKE ALL ON DATABASE {BENCHMARK_DATABASE_NAME} FROM {ro_user}")
            )
            await conn.execute(
                text(f"GRANT CONNECT ON DATABASE {BENCHMARK_DATABASE_NAME} TO {ro_user}")
            )
            await conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {ro_user}"))
            await conn.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {ro_user}"))
            await conn.execute(
                text(
                    f"ALTER DEFAULT PRIVILEGES FOR ROLE {owner_user} IN SCHEMA public "
                    f"GRANT SELECT ON TABLES TO {ro_user}"
                )
            )
    finally:
        await test_engine.dispose()

    env = os.environ.copy()
    env["INSIGHTOPS_DATABASE_URL"] = settings.database_url.get_secret_value()
    env["INSIGHTOPS_DATABASE_READONLY_URL"] = settings.database_readonly_url.get_secret_value()
    upgrade = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if upgrade.returncode != 0:
        raise RuntimeError(f"Alembic upgrade head failed on insightops_test: {upgrade.stderr}")


def _write_deterministic_pdf(pdf_seed: PDFDocumentSeed, target_dir: Path) -> Path:
    pdf_path = target_dir / pdf_seed.filename
    doc: Any = cast(Any, pymupdf).open()
    page = doc.new_page()
    y = 56.0
    for title_line in textwrap.wrap(pdf_seed.title, width=62):
        page.insert_text((50, y), title_line, fontsize=12.5)
        y += 20.0
    y += 10.0
    for line in pdf_seed.body_lines:
        for wrapped in textwrap.wrap(line, width=76):
            page.insert_text((50, y), wrapped, fontsize=10.5)
            y += 18.0
        y += 6.0
    doc.set_metadata({})
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


class BenchmarkSeeder:
    """Resets and seeds one deterministic BenchmarkScenario into isolated test infra."""

    def __init__(
        self,
        settings: Settings,
        db_manager: DatabaseManager,
        retriever: HybridRetriever,
    ) -> None:
        assert_isolated_benchmark_db(settings)
        self._settings = settings
        self._db_manager = db_manager
        self._retriever = retriever
        self._ro_user = (
            make_url(settings.database_readonly_url.get_secret_value()).username or "insightops_ro"
        )

    async def reset_and_seed(self, scenario: BenchmarkScenario) -> dict[str, Any]:
        """Wipe previous benchmark state and seed SQL, Qdrant PDFs, and KG for one scenario."""
        assert_isolated_benchmark_db(self._settings)

        # 1. Reset benchmark SQL tables + platform tables in insightops_test
        async with self._db_manager.session() as session:
            existing_tables_res = await session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename LIKE 'bench_%'"
                )
            )
            for row in existing_tables_res.fetchall():
                tname = str(row[0])
                await session.execute(text(f'DROP TABLE IF EXISTS "{tname}" CASCADE'))

            await session.execute(delete(KGEdgeRecord))
            await session.execute(delete(KGNodeRecord))
            await session.execute(delete(DocumentChunkRecord))
            await session.execute(delete(SourceDocumentRecord))
            await session.execute(delete(IngestionJobRecord))
            await session.execute(delete(AuditLogRecord))
            await session.execute(delete(InvestigationRecord))

            # Seed scenario SQL tables and grant read-only access to insightops_ro
            for tbl in scenario.sql_tables:
                col_defs = ", ".join(f'"{c_name}" {c_type}' for c_name, c_type in tbl.columns)
                await session.execute(text(f'CREATE TABLE "{tbl.table_name}" ({col_defs})'))
                await session.execute(
                    text(f'GRANT SELECT ON TABLE "{tbl.table_name}" TO {self._ro_user}')
                )
                if tbl.rows:
                    col_names = [c_name for c_name, _ in tbl.columns]
                    quoted_cols = ", ".join(f'"{c}"' for c in col_names)
                    bind_params = ", ".join(f":{c}" for c in col_names)
                    insert_stmt = text(
                        f'INSERT INTO "{tbl.table_name}" ({quoted_cols}) VALUES ({bind_params})'
                    )
                    for row_dict in tbl.rows:
                        await session.execute(insert_stmt, row_dict)
            await session.commit()

        # 2. Reset dedicated benchmark Qdrant collection cleanly
        await self._retriever.delete_collection()
        await self._retriever.ensure_collection()

        # 3. Generate deterministic PDFs & ingest into Postgres + Qdrant
        indexed_chunks = 0
        ingested_docs: list[str] = []
        if scenario.pdf_documents:
            with tempfile.TemporaryDirectory(prefix=f"bench_{scenario.scenario_id}_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                async with self._db_manager.session() as session:
                    pipeline = IngestionPipeline(
                        IngestionRepository(session),
                        retriever=self._retriever,
                    )
                    for pdf_seed in scenario.pdf_documents:
                        pdf_file = _write_deterministic_pdf(pdf_seed, tmp_path)
                        source_id = f"doc:{pdf_seed.filename}"
                        result = await pipeline.ingest_document(
                            pdf_file,
                            parser_tier=ParserTier.FAST,
                            source_id=source_id,
                            force=True,
                        )
                        indexed_chunks += result.indexed_chunk_count
                        ingested_docs.append(source_id)
                    await session.commit()

        # 4. Seed Knowledge Graph nodes and edges
        node_ids: dict[str, UUID] = {}
        if scenario.kg_nodes:
            async with self._db_manager.session() as session:
                kg_repo = KnowledgeGraphRepository(session)
                kg_ev = EvidenceRef(
                    source_type=EvidenceSourceType.KG,
                    source_id=f"kg:{scenario.scenario_id}",
                    content_hash=sha256(f"bench_kg:{scenario.scenario_id}".encode()).hexdigest(),
                    excerpt=f"Benchmark Knowledge Graph registry for {scenario.scenario_id}.",
                )
                for n_seed in scenario.kg_nodes:
                    node = KGNode(
                        label=n_seed.label,
                        node_type=n_seed.node_type,
                        properties=dict(n_seed.properties),
                        evidence=(kg_ev,),
                    )
                    await kg_repo.create_node(node)
                    node_ids[n_seed.label] = node.id

                for e_seed in scenario.kg_edges:
                    edge_ev = EvidenceRef(
                        source_type=EvidenceSourceType.KG,
                        source_id=f"kg:{scenario.scenario_id}",
                        content_hash=sha256(
                            f"bench_edge:{scenario.scenario_id}:{e_seed.source_label}:"
                            f"{e_seed.relation_type}:{e_seed.target_label}".encode()
                        ).hexdigest(),
                        excerpt=e_seed.evidence_excerpt,
                    )
                    await kg_repo.create_edge(
                        KGEdge(
                            source_node_id=node_ids[e_seed.source_label],
                            target_node_id=node_ids[e_seed.target_label],
                            relation_type=e_seed.relation_type,
                            properties=dict(e_seed.properties),
                            evidence=(edge_ev,),
                        )
                    )
                await session.commit()

        return {
            "scenario_id": scenario.scenario_id,
            "sql_tables": [t.table_name for t in scenario.sql_tables],
            "pdf_docs": ingested_docs,
            "indexed_chunks": indexed_chunks,
            "kg_nodes": len(scenario.kg_nodes),
            "kg_edges": len(scenario.kg_edges),
        }
