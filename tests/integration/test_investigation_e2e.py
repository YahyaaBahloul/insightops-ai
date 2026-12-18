"""E2E integration test for POST/GET /api/v1/investigations against live Postgres & Qdrant."""

from collections.abc import Sequence
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import httpx
import pymupdf
import pytest
from pydantic import BaseModel
from sqlalchemy import delete, text

from insightops.core.config import Settings
from insightops.domain import (
    EntityType,
    EpistemicStatus,
    EvidenceRef,
    EvidenceSourceType,
    KGEdge,
    KGNode,
    ParserTier,
)
from insightops.ingestion import IngestionPipeline
from insightops.intelligence.llm import LLMMessage, LLMResponse, LLMUsage, StructuredResponse
from insightops.intelligence.llm.protocol import SchemaT
from insightops.intelligence.retrieval import HybridRetriever
from insightops.intelligence.symbolic import PolicyOperator
from insightops.main import create_app
from insightops.orchestration import (
    DetectiveExtraction,
    DetectiveToolPlan,
    DocumentSearchCall,
    InvestigationReport,
    KGTraversalCall,
    ProposedClaim,
    ProposedNumericFact,
    ProposedPolicyRule,
    SQLToolCall,
    SynthesisNarrative,
)
from insightops.persistence import (
    AuditLogRecord,
    DatabaseManager,
    DocumentChunkRecord,
    IngestionJobRecord,
    IngestionRepository,
    InvestigationRecord,
    InvestigationRepository,
    KGEdgeRecord,
    KGNodeRecord,
    KnowledgeGraphRepository,
    SourceDocumentRecord,
)

pytestmark = pytest.mark.integration


class _E2EMockProvider:
    """Deterministic ModelProvider exercising live SQL, Qdrant, KG, and Z3 tools via API."""

    def __init__(self, *, pdf_source_id: str, table_name: str, kg_actor: str) -> None:
        self._pdf_source_id = pdf_source_id
        self._table_name = table_name
        self._kg_actor = kg_actor
        self._plan_calls = 0

    @property
    def model_name(self) -> str:
        return "e2e-mock-provider"

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(content="ok", usage=LLMUsage(model_name=self.model_name))

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        response_schema: type[SchemaT],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
        max_retries: int = 2,
    ) -> StructuredResponse[SchemaT]:
        usage = LLMUsage(model_name=self.model_name, latency_ms=3.0, json_valid=True)
        if response_schema is DetectiveToolPlan:
            self._plan_calls += 1
            if self._plan_calls == 1:
                parsed: BaseModel = DetectiveToolPlan(
                    rationale="Query SQL disbursements, search PDF decree, and traverse KG.",
                    sql_queries=[
                        SQLToolCall(
                            sql=f"SELECT dossier_id, disbursed_eur FROM {self._table_name}",
                        ),
                    ],
                    document_queries=[
                        DocumentSearchCall(
                            query="plafond annuel subvention 8000 EUR",
                            top_k=2,
                        ),
                    ],
                    kg_queries=[
                        KGTraversalCall(
                            entity_query=self._kg_actor,
                        ),
                    ],
                )
            else:
                parsed = DetectiveToolPlan(rationale="No extra tools needed.")
        elif response_schema is DetectiveExtraction:
            # Evidence pool order: [0]=SQL disbursements, [1]=PDF decree, [2]=KG
            parsed = DetectiveExtraction(
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="sql_disbursed",
                        metric="annual_aid_eur",
                        value=12000.0,
                        entity="FT-E2E-1",
                        period="2026",
                        unit="EUR",
                        evidence_idx=0,
                    ),
                    ProposedNumericFact(
                        fact_id="pdf_cap_value",
                        metric="annual_aid_eur",
                        value=8000.0,
                        entity="FT-E2E-1",
                        period="2026",
                        unit="EUR",
                        evidence_idx=1,
                    ),
                ],
                policy_rules=[
                    ProposedPolicyRule(
                        rule_id="decree_cap_e2e",
                        name="Decree Annual Cap",
                        metric="annual_aid_eur",
                        operator=PolicyOperator.LE,
                        threshold=8000.0,
                        entity_scope="FT-E2E-1",
                        period_scope="2026",
                        evidence_idx=1,
                    )
                ],
                claims=[
                    ProposedClaim(
                        statement="SQL disbursed 12,000 EUR vs PDF decree cap of 8,000 EUR.",
                        confidence=0.95,
                        evidence_indices=[0, 1],
                    )
                ],
                hypothesis_title="Subsidy Discrepancy Audit",
                hypothesis_description="SQL disbursement exceeds PDF decree ceiling.",
            )
        elif response_schema is SynthesisNarrative:
            parsed = SynthesisNarrative(
                executive_summary=(
                    "Detected SQL-vs-PDF subsidy contradiction (12,000 EUR vs 8,000 EUR cap), "
                    "policy/Z3 UNSAT violation, and KG conflict of interest."
                ),
                key_findings=["Policy violation: 12000 > 8000 EUR.", "Cross-source contradiction."],
            )
        else:
            raise AssertionError(f"Unexpected schema {response_schema}")
        return StructuredResponse[SchemaT](
            parsed=cast(SchemaT, parsed),
            raw_text=parsed.model_dump_json(),
            usage=usage,
        )

    async def flush_model(self, *, model: str | None = None) -> None:
        return None

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        return True, "ok"

    async def close(self) -> None:
        return None


async def test_investigation_api_post_get_and_audit_persistence_e2e(
    integration_settings: Settings,
    tmp_path: Path,
) -> None:
    """POST/GET /api/v1/investigations executes live SQL+Qdrant+KG+Z3 and persists audit logs."""
    suffix = uuid4().hex[:8]
    table_name = f"test_e2e_subsidy_{suffix}"
    pdf_source_id = f"doc:decree_{suffix}.pdf"
    kg_actor = f"Director_{suffix}"
    kg_trainer = f"Trainer_{suffix}"
    kg_vendor = f"Vendor_{suffix}"

    # Create real PDF decree
    pdf_path = tmp_path / f"decree_{suffix}.pdf"
    pdf_doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = pdf_doc.new_page()
    page.insert_text(
        (60, 72),
        "Decret 2026-412: Le plafond annuel de subvention est fixe a 8000 EUR maximum.",
    )
    pdf_doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    pdf_doc.close()  # type: ignore[no-untyped-call]

    db_manager = DatabaseManager(integration_settings)
    retriever = HybridRetriever.from_settings(
        integration_settings,
        collection_suffix=f"m5_e2e_{suffix}",
    )

    created_doc_ids: list[UUID] = []
    created_job_ids: list[UUID] = []
    created_node_ids: list[UUID] = []
    created_edge_ids: list[UUID] = []
    created_inv_id: UUID | None = None

    try:
        # Seed SQL table, PDF into Qdrant, and KG conflict chain
        async with db_manager.session() as session:
            await session.execute(
                text(
                    f"""
                    CREATE TABLE {table_name} (
                        dossier_id VARCHAR(32) PRIMARY KEY,
                        disbursed_eur DOUBLE PRECISION NOT NULL
                    )
                    """
                )
            )
            await session.execute(text(f"GRANT SELECT ON {table_name} TO insightops_ro"))
            await session.execute(
                text(
                    f"INSERT INTO {table_name} (dossier_id, disbursed_eur) "
                    "VALUES ('FT-E2E-1', 12000.0)"
                )
            )

            ing_repo = IngestionRepository(session)
            pipeline = IngestionPipeline(ing_repo, retriever=retriever)
            doc_res = await pipeline.ingest_document(
                pdf_path,
                parser_tier=ParserTier.FAST,
                source_id=pdf_source_id,
            )
            created_doc_ids.append(doc_res.document.id)
            created_job_ids.append(doc_res.job.id)

            kg_ev = (
                EvidenceRef(
                    source_type=EvidenceSourceType.KG,
                    source_id=f"kg:e2e:{suffix}",
                    content_hash="9" * 64,
                    excerpt="Registry link",
                ),
            )
            kg_repo = KnowledgeGraphRepository(session)
            n_actor = await kg_repo.create_node(
                KGNode(node_type=EntityType.PERSON, label=kg_actor, evidence=kg_ev)
            )
            n_trainer = await kg_repo.create_node(
                KGNode(node_type=EntityType.ORGANIZATION, label=kg_trainer, evidence=kg_ev)
            )
            n_vendor = await kg_repo.create_node(
                KGNode(node_type=EntityType.ORGANIZATION, label=kg_vendor, evidence=kg_ev)
            )
            created_node_ids.extend([n_actor.id, n_trainer.id, n_vendor.id])

            for src_id, rel, dst_id in (
                (n_actor.id, "DIRECTOR_OF", n_trainer.id),
                (n_vendor.id, "SUBSIDIARY_OF", n_trainer.id),
                (n_actor.id, "AWARDS_CONTRACT_TO", n_vendor.id),
            ):
                edge = await kg_repo.create_edge(
                    KGEdge(
                        source_node_id=src_id,
                        target_node_id=dst_id,
                        relation_type=rel,
                        evidence=kg_ev,
                    )
                )
                created_edge_ids.append(edge.id)

            await session.commit()

        provider = _E2EMockProvider(
            pdf_source_id=pdf_source_id,
            table_name=table_name,
            kg_actor=kg_actor,
        )
        app = create_app(
            integration_settings,
            model_provider=provider,
            retriever=retriever,
        )
        transport = httpx.ASGITransport(app=app)

        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                post_resp = await client.post(
                    "/api/v1/investigations",
                    json={
                        "question": "Audit dossier FT-E2E-1 subsidy compliance and KG governance.",
                        "scope": {"dossier_id": "FT-E2E-1"},
                        "max_iterations": 2,
                    },
                    headers={"X-Request-ID": f"req-e2e-{suffix}"},
                )
                assert post_resp.status_code == 201, post_resp.text
                report = InvestigationReport.model_validate(post_resp.json())
                created_inv_id = report.investigation_id

                assert report.final_verdict == EpistemicStatus.CONTRADICTED
                assert len(report.contradictions) >= 1
                assert len(report.counterexamples) >= 2
                assert any(
                    ref.source_type == EvidenceSourceType.SQL for ref in report.evidence_refs
                )
                assert any(
                    ref.source_type == EvidenceSourceType.DOCUMENT and ref.char_end is not None
                    for ref in report.evidence_refs
                )
                assert any(ref.source_type == EvidenceSourceType.KG for ref in report.evidence_refs)
                assert len(report.trace_steps) >= 5

                # GET persisted investigation returns exact stored report
                get_resp = await client.get(f"/api/v1/investigations/{report.investigation_id}")
                assert get_resp.status_code == 200
                fetched = InvestigationReport.model_validate(get_resp.json())
                assert fetched.investigation_id == report.investigation_id
                assert fetched.final_verdict == report.final_verdict
                assert len(fetched.trace_steps) == len(report.trace_steps)

                # GET paginated list of investigations includes our newly persisted run
                list_resp = await client.get("/api/v1/investigations?limit=10&offset=0")
                assert list_resp.status_code == 200
                list_body = list_resp.json()
                assert list_body["total"] >= 1
                assert list_body["limit"] == 10
                assert list_body["offset"] == 0
                listed_ids = {item["investigation_id"] for item in list_body["items"]}
                assert str(report.investigation_id) in listed_ids
                matching_item = next(
                    item
                    for item in list_body["items"]
                    if item["investigation_id"] == str(report.investigation_id)
                )
                assert matching_item["final_verdict"] == EpistemicStatus.CONTRADICTED.value
                assert matching_item["contradiction_count"] >= 1
                assert matching_item["counterexample_count"] >= 2

                # Unknown ID returns 404
                missing_resp = await client.get(f"/api/v1/investigations/{uuid4()}")
                assert missing_resp.status_code == 404

            # Verify audit_logs persisted in PostgreSQL with X-Request-ID correlation
            async with db_manager.session() as verify_session:
                inv_repo = InvestigationRepository(verify_session)
                logs = await inv_repo.list_audit_logs(report.investigation_id)
                assert len(logs) == len(report.trace_steps)
                assert all(log["request_id"] == f"req-e2e-{suffix}" for log in logs)
        finally:
            await app.state.db_manager.dispose()
    finally:
        await retriever.delete_collection()
        await retriever.close()
        async with db_manager.session() as cleanup:
            await cleanup.execute(text(f"DROP TABLE IF EXISTS {table_name}"))
            if created_inv_id is not None:
                await cleanup.execute(
                    delete(AuditLogRecord).where(AuditLogRecord.investigation_id == created_inv_id)
                )
                await cleanup.execute(
                    delete(InvestigationRecord).where(InvestigationRecord.id == created_inv_id)
                )
            if created_edge_ids:
                await cleanup.execute(
                    delete(KGEdgeRecord).where(KGEdgeRecord.id.in_(created_edge_ids))
                )
            if created_node_ids:
                await cleanup.execute(
                    delete(KGNodeRecord).where(KGNodeRecord.id.in_(created_node_ids))
                )
            if created_doc_ids:
                await cleanup.execute(
                    delete(DocumentChunkRecord).where(
                        DocumentChunkRecord.document_id.in_(created_doc_ids)
                    )
                )
                await cleanup.execute(
                    delete(SourceDocumentRecord).where(SourceDocumentRecord.id.in_(created_doc_ids))
                )
            if created_job_ids:
                await cleanup.execute(
                    delete(IngestionJobRecord).where(IngestionJobRecord.id.in_(created_job_ids))
                )
            await cleanup.commit()
        await db_manager.dispose()
