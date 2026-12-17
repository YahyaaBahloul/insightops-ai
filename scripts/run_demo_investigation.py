#!/usr/bin/env python3
"""End-to-end Milestone 5 demo: France Travail regional performance & subsidy compliance audit."""

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pymupdf
from pydantic import BaseModel
from sqlalchemy import text

from insightops.agents.tools import (
    DocumentSearchTool,
    KnowledgeGraphTool,
    SafeSQLTool,
    ToolRegistry,
)
from insightops.core.config import Settings, get_settings
from insightops.domain import (
    EntityType,
    EvidenceRef,
    EvidenceSourceType,
    KGEdge,
    KGNode,
    ParserTier,
)
from insightops.ingestion import IngestionPipeline
from insightops.intelligence.llm import (
    LLMMessage,
    LLMResponse,
    LLMUsage,
    ModelProvider,
    OllamaModelProvider,
    StructuredResponse,
)
from insightops.intelligence.llm.protocol import SchemaT
from insightops.intelligence.retrieval import HybridRetriever
from insightops.intelligence.symbolic import PolicyOperator, SymbolicVerificationEngine
from insightops.orchestration import (
    DetectiveExtraction,
    DetectiveToolPlan,
    DocumentSearchCall,
    InvestigationOrchestrator,
    InvestigationReport,
    KGTraversalCall,
    ProposedClaim,
    ProposedMixShiftSegment,
    ProposedNumericFact,
    ProposedPolicyRule,
    ProposedRelationalFact,
    SQLToolCall,
    SynthesisNarrative,
)
from insightops.persistence import (
    DatabaseManager,
    IngestionRepository,
    InvestigationRepository,
    KnowledgeGraphRepository,
)


def _create_demo_decree_pdf(path: Path) -> Path:
    """Generate a realistic France Travail signed decree & dossier excerpt PDF."""
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    doc.set_metadata({})
    page = doc.new_page()
    page.insert_text(
        (60, 72),
        "Decret n° 2026-412 — Programme Aide Emploi Renforce (France Travail)\n\n"
        "Article 4 (Plafond annuel d'aide) : Le montant maximum de la subvention annuelle "
        "versee au titre du programme Aide Emploi Renforce est strictement plafonne a "
        "8000 EUR par dossier beneficiaire.\n\n"
        "Dossier FT-2026-8841 — Atelier Nordique SAS :\n"
        "- Contrat declare dans le dossier signe : CDI temps plein.\n"
        "- Montant subvention valide sur le decret : 8000 EUR maximum.\n"
        "- Organisme de formation associe : FormaPro Formation SAS.",
    )
    doc.save(str(path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return path


async def seed_france_travail_demo(
    db_manager: DatabaseManager,
    retriever: HybridRetriever,
    work_dir: Path,
) -> dict[str, Any]:
    """Seed Postgres demo tables, KG conflict-of-interest chain, and Qdrant decree PDF."""
    # 1. Seed structured SQL tables (readable by insightops_ro)
    async with db_manager.session() as session:
        await session.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS demo_ft_regional_placements (
                    region VARCHAR(64) NOT NULL,
                    period VARCHAR(16) NOT NULL,
                    placed_count INTEGER NOT NULL,
                    cohort_size INTEGER NOT NULL,
                    PRIMARY KEY (region, period)
                )
                """
            )
        )
        await session.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS demo_ft_subsidy_disbursements (
                    dossier_id VARCHAR(64) PRIMARY KEY,
                    beneficiary VARCHAR(128) NOT NULL,
                    program VARCHAR(128) NOT NULL,
                    period VARCHAR(16) NOT NULL,
                    disbursed_eur DOUBLE PRECISION NOT NULL,
                    contract_type VARCHAR(16) NOT NULL
                )
                """
            )
        )
        await session.execute(
            text(
                "GRANT SELECT ON demo_ft_regional_placements, "
                "demo_ft_subsidy_disbursements TO insightops_ro"
            )
        )

        # Classic Simpson's Paradox dataset:
        # Ile-de-France: 60% -> 62% (+2pp, cohort 500 -> 300)
        # Hauts-de-France: 32% -> 37% (+5pp, cohort 500 -> 900)
        # Aggregate: 46.0% -> 43.25% (-2.75pp despite every region improving!)
        await session.execute(
            text(
                """
                INSERT INTO demo_ft_regional_placements (region, period, placed_count, cohort_size)
                VALUES
                    ('Ile-de-France', '2026-Q2', 300, 500),
                    ('Ile-de-France', '2026-Q3', 186, 300),
                    ('Hauts-de-France', '2026-Q2', 160, 500),
                    ('Hauts-de-France', '2026-Q3', 333, 900)
                ON CONFLICT (region, period) DO UPDATE SET
                    placed_count = EXCLUDED.placed_count,
                    cohort_size = EXCLUDED.cohort_size
                """
            )
        )

        # Subsidy cap breach + SQL-vs-PDF contradiction (12k vs 8k EUR, CDD vs CDI)
        await session.execute(
            text(
                """
                INSERT INTO demo_ft_subsidy_disbursements
                    (dossier_id, beneficiary, program, period, disbursed_eur, contract_type)
                VALUES
                    ('FT-2026-8841', 'Atelier Nordique SAS', 'Aide Emploi Renforce',
                     '2026', 12000.0, 'CDD')
                ON CONFLICT (dossier_id) DO UPDATE SET
                    disbursed_eur = EXCLUDED.disbursed_eur,
                    contract_type = EXCLUDED.contract_type
                """
            )
        )

        # 2. Seed KG Conflict-of-Interest chain idempotently
        kg_repo = KnowledgeGraphRepository(session)
        existing_nodes = await kg_repo.list_nodes()
        by_label = {n.label: n for n in existing_nodes}

        kg_ev = (
            EvidenceRef(
                source_type=EvidenceSourceType.KG,
                source_id="kg:demo_registry_2026",
                content_hash=sha256(b"demo_ft_registry_2026").hexdigest(),
                excerpt="INPI/BODACC registry: Jean-Luc Moreau directs FormaPro Formation SAS.",
            ),
        )

        async def _ensure_node(label: str, ntype: EntityType) -> KGNode:
            if label in by_label:
                return by_label[label]
            created = await kg_repo.create_node(
                KGNode(node_type=ntype, label=label, evidence=kg_ev)
            )
            by_label[label] = created
            return created

        director = await _ensure_node("Jean-Luc Moreau", EntityType.PERSON)
        trainer = await _ensure_node("FormaPro Formation SAS", EntityType.ORGANIZATION)
        beneficiary = await _ensure_node("Atelier Nordique SAS", EntityType.ORGANIZATION)

        existing_edges = {
            (e.source_node_id, e.relation_type, e.target_node_id)
            for node in (director, trainer, beneficiary)
            for e in await kg_repo.get_edges_for_node(node.id, direction="outgoing")
        }
        desired_edges = [
            (director.id, "DIRECTOR_OF", trainer.id),
            (beneficiary.id, "SUBSIDIARY_OF", trainer.id),
            (director.id, "AWARDS_CONTRACT_TO", beneficiary.id),
        ]
        for src_id, rel, dst_id in desired_edges:
            if (src_id, rel, dst_id) not in existing_edges:
                await kg_repo.create_edge(
                    KGEdge(
                        source_node_id=src_id,
                        target_node_id=dst_id,
                        relation_type=rel,
                        weight=1.0,
                        evidence=kg_ev,
                    )
                )

        # 3. Reset demo Qdrant collection so repeated demo runs never accumulate duplicate points
        await retriever.delete_collection()
        pdf_path = _create_demo_decree_pdf(work_dir / "decret_2026_412_france_travail.pdf")
        ing_repo = IngestionRepository(session)
        pipeline = IngestionPipeline(ing_repo, retriever=retriever)
        doc_result = await pipeline.ingest_document(
            pdf_path,
            parser_tier=ParserTier.FAST,
            source_id="doc:decret_2026_412_france_travail.pdf",
            force=True,
        )
        await session.commit()

    return {
        "pdf_source_id": "doc:decret_2026_412_france_travail.pdf",
        "document_id": str(doc_result.document.id),
        "chunks_indexed": doc_result.indexed_chunk_count,
    }


class _DemoMockModelProvider:
    """Deterministic scripted ModelProvider exercising real SQL, Qdrant, KG, and Judge tools."""

    def __init__(self, *, pdf_source_id: str) -> None:
        self._pdf_source_id = pdf_source_id
        self._plan_calls = 0
        self._extract_calls = 0

    @property
    def model_name(self) -> str:
        return "mock-detective-demo"

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        usage = LLMUsage(model_name=self.model_name, latency_ms=1.0)
        return LLMResponse(content="ok", usage=usage)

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
        usage = LLMUsage(model_name=self.model_name, latency_ms=2.0, json_valid=True)

        if response_schema is DetectiveToolPlan:
            self._plan_calls += 1
            if self._plan_calls == 1:
                parsed: BaseModel = DetectiveToolPlan(
                    rationale=(
                        "Gather regional placement SQL metrics, subsidy disbursements, "
                        "signed Decree 2026-412 PDF clauses, and KG governance links."
                    ),
                    sql_queries=[
                        SQLToolCall(
                            sql=(
                                "SELECT region, period, placed_count, cohort_size "
                                "FROM demo_ft_regional_placements ORDER BY region, period"
                            ),
                        ),
                        SQLToolCall(
                            sql=(
                                "SELECT dossier_id, beneficiary, disbursed_eur, contract_type "
                                "FROM demo_ft_subsidy_disbursements"
                            ),
                        ),
                    ],
                    document_queries=[
                        DocumentSearchCall(
                            query="plafond annuel subvention 8000 EUR FT-2026-8841 CDI",
                            top_k=3,
                        ),
                    ],
                    kg_queries=[
                        KGTraversalCall(
                            entity_query="Jean-Luc Moreau",
                            target_query="Atelier Nordique SAS",
                        ),
                    ],
                )
            else:
                # Iteration 2: intentionally repeat 1 call (to show fingerprint dedup) + refine
                parsed = DetectiveToolPlan(
                    rationale="Re-verify evidence after Symbolic Judge feedback.",
                    document_queries=[
                        DocumentSearchCall(
                            query="plafond annuel subvention 8000 EUR FT-2026-8841 CDI",
                            top_k=3,
                        )
                    ],
                )
            return StructuredResponse[SchemaT](
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is DetectiveExtraction:
            self._extract_calls += 1
            # Evidence pool order: [0]=placements SQL, [1]=disbursements SQL, [2]=decree PDF, [3]=KG
            parsed = DetectiveExtraction(
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="sql_disbursed_aid",
                        metric="annual_aid_eur",
                        value=12000.0,
                        entity="FT-2026-8841",
                        period="2026",
                        unit="EUR",
                        evidence_idx=1,
                    ),
                    ProposedNumericFact(
                        fact_id="pdf_decree_aid_value",
                        metric="annual_aid_eur",
                        value=8000.0,
                        entity="FT-2026-8841",
                        period="2026",
                        unit="EUR",
                        evidence_idx=2,
                    ),
                ],
                policy_rules=[
                    ProposedPolicyRule(
                        rule_id="decree_2026_412_cap",
                        name="Decret 2026-412 Annual Subsidy Cap (8000 EUR)",
                        metric="annual_aid_eur",
                        operator=PolicyOperator.LE,
                        threshold=8000.0,
                        entity_scope="FT-2026-8841",
                        period_scope="2026",
                        evidence_idx=2,
                    )
                ],
                relational_facts=[
                    ProposedRelationalFact(
                        fact_id="sql_contract_type",
                        predicate="CONTRACT_TYPE",
                        subject="FT-2026-8841",
                        target="CDD",
                        evidence_idx=1,
                    ),
                    ProposedRelationalFact(
                        fact_id="pdf_contract_type",
                        predicate="CONTRACT_TYPE",
                        subject="FT-2026-8841",
                        target="CDI",
                        evidence_idx=2,
                    ),
                ],
                mix_shift_segments=[
                    ProposedMixShiftSegment(
                        segment="Ile-de-France",
                        p1_numerator=300.0,
                        p1_denominator=500.0,
                        p2_numerator=186.0,
                        p2_denominator=300.0,
                        evidence_idx=0,
                    ),
                    ProposedMixShiftSegment(
                        segment="Hauts-de-France",
                        p1_numerator=160.0,
                        p1_denominator=500.0,
                        p2_numerator=333.0,
                        p2_denominator=900.0,
                        evidence_idx=0,
                    ),
                ],
                claims=[
                    ProposedClaim(
                        statement=(
                            "National placement rate fell 46.0% -> 43.25% due to regional "
                            "mix-shift (Simpson's Paradox), while both regions improved."
                        ),
                        confidence=0.95,
                        evidence_indices=[0],
                    ),
                    ProposedClaim(
                        statement=(
                            "Dossier FT-2026-8841 disbursed 12,000 EUR in SQL, violating "
                            "Decree 2026-412's 8,000 EUR cap and contradicting CDI vs CDD."
                        ),
                        confidence=0.98,
                        evidence_indices=[1, 2],
                    ),
                ],
                hypothesis_title="France Travail Q3 Regional Mix-Shift & Subsidy Audit",
                hypothesis_description=(
                    "National placement dip is Simpson's Paradox mix-shift; dossier FT-2026-8841 "
                    "exhibits a 4,000 EUR cap breach, SQL/PDF contradiction, and KG conflict."
                ),
            )
            return StructuredResponse[SchemaT](
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is SynthesisNarrative:
            parsed = SynthesisNarrative(
                executive_summary=(
                    "Audit concluded CONTRADICTED with three verified anomalies: "
                    "(1) Simpson's Paradox in regional placements (national rate dipped 46.0% -> "
                    "43.25% even though Ile-de-France improved 60%->62% and Hauts-de-France "
                    "improved 32%->37%), (2) Dossier FT-2026-8841 disbursed 12,000 EUR in SQL vs "
                    "the 8,000 EUR Decree 2026-412 cap (Z3 UNSAT core + SQL/PDF contradiction on "
                    "both amount and CDD vs CDI), and (3) Datalog conflict-of-interest linking "
                    "Jean-Luc Moreau -> FormaPro Formation SAS -> Atelier Nordique SAS."
                ),
                key_findings=[
                    "Simpson's Paradox detected: rate_effect > 0, mix_effect < 0.",
                    "Policy & Z3 UNSAT violation: 12,000 EUR disbursed exceeds 8,000 EUR ceiling.",
                    "Cross-source contradiction: SQL (12,000 EUR / CDD) vs PDF (8,000 EUR / CDI).",
                    "KG Conflict of Interest: CONFLICT_OF_INTEREST("
                    "Jean-Luc Moreau, Atelier Nordique SAS).",
                ],
            )
            return StructuredResponse[SchemaT](
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        raise RuntimeError(f"Unexpected schema in demo mock provider: {response_schema}")

    async def flush_model(self, *, model: str | None = None) -> None:
        return None

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        return True, "mock provider ready"

    async def close(self) -> None:
        return None


def _print_report(report: InvestigationReport) -> None:
    print("\n" + "=" * 88)
    print(f"INSIGHTOPS AI — INVESTIGATION REPORT ({report.investigation_id})")
    print("=" * 88)
    print(f"Question       : {report.question}")
    print(f"Final Verdict  : {report.final_verdict.value}")
    print(f"Iterations Used: {report.iterations_used}/{report.max_iterations}")
    print("\n--- Step-by-Step Trace (Detective -> Judge -> Self-Correction -> Synthesis) ---")
    for step in report.trace_steps:
        print(
            f"  [{step.step_index:02d}] iter={step.iteration} "
            f"{step.node:<16} | {step.actor:<22} | {step.summary}"
        )

    print("\n--- Executive Summary ---")
    print(report.executive_summary)

    if report.contradictions:
        print(f"\n--- Cross-Source Contradiction Witnesses ({len(report.contradictions)}) ---")
        for cw in report.contradictions:
            print(f"  * [{cw.rule_name}] {cw.explanation}")

    if report.counterexamples:
        print(f"\n--- Symbolic Counterexample Witnesses ({len(report.counterexamples)}) ---")
        for ce in report.counterexamples:
            print(f"  * [{ce.layer.value}:{ce.rule_name}] {ce.explanation}")
            if ce.conflicting_ids:
                print(f"      conflicting_ids={list(ce.conflicting_ids)}")

    print(f"\n--- Grounded EvidenceRefs ({len(report.evidence_refs)}) ---")
    for ref in report.evidence_refs:
        loc = (
            f"page={ref.page_number} chars=[{ref.char_start}:{ref.char_end}]"
            if ref.source_type == EvidenceSourceType.DOCUMENT
            else f"row_digest={(ref.row_digest or '')[:12]}"
            if ref.source_type == EvidenceSourceType.SQL
            else f"hash={ref.content_hash[:12]}"
        )
        print(f"  * ({ref.source_type.value}) {ref.source_id} [{loc}]")
    print("=" * 88)


async def _run_demo(args: argparse.Namespace) -> int:
    settings: Settings = get_settings()
    db_manager = DatabaseManager(settings)
    retriever = HybridRetriever.from_settings(settings, collection_suffix="demo_ft")

    try:
        pg_ok, pg_msg = await db_manager.check_health()
        if not pg_ok:
            print(f"Error: PostgreSQL unavailable: {pg_msg}", file=sys.stderr)
            return 1

        with tempfile.TemporaryDirectory(prefix="insightops_demo_") as tmp:
            seed_info = await seed_france_travail_demo(db_manager, retriever, Path(tmp))
            print(
                f"Seeded France Travail demo scenario: PDF={seed_info['pdf_source_id']} "
                f"({seed_info['chunks_indexed']} chunks indexed) + SQL tables + KG chain."
            )

            provider: ModelProvider
            if args.mock:
                provider = _DemoMockModelProvider(pdf_source_id=str(seed_info["pdf_source_id"]))
            else:
                ollama = OllamaModelProvider.from_settings(settings, model_name=args.model)
                healthy, detail = await ollama.check_health()
                if not healthy:
                    await ollama.close()
                    print(f"Error: {detail}", file=sys.stderr)
                    print(
                        "Start Ollama via `./scripts/start_ollama_m1.sh` or pass `--mock`.",
                        file=sys.stderr,
                    )
                    return 1
                provider = ollama

            try:
                registry = ToolRegistry(
                    sql_tool=SafeSQLTool(db_manager),
                    retrieval_tool=DocumentSearchTool(retriever),
                    kg_tool=KnowledgeGraphTool(db_manager),
                )
                orchestrator = InvestigationOrchestrator(
                    provider=provider,
                    tool_registry=registry,
                    symbolic_engine=SymbolicVerificationEngine(),
                    default_max_iterations=args.max_iterations,
                )
                report = await orchestrator.run(
                    args.question,
                    scope={"program": "Aide Emploi Renforce", "dossier_id": "FT-2026-8841"},
                    max_iterations=args.max_iterations,
                )

                async with db_manager.session() as session:
                    inv_repo = InvestigationRepository(session)
                    await inv_repo.save_investigation(report, request_id="demo-cli")
                    await session.commit()

                _print_report(report)
            finally:
                await provider.close()
    finally:
        await retriever.close()
        await db_manager.dispose()
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run the InsightOps AI France Travail neuro-symbolic demo investigation."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock ModelProvider against live Postgres, Qdrant, and Z3.",
    )
    parser.add_argument(
        "--model",
        default=settings.ollama_model,
        help=f"Local Ollama model name for live mode (default: {settings.ollama_model}).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum Detective -> Judge self-correction iterations (default: 3).",
    )
    parser.add_argument(
        "--question",
        default=(
            "Audit France Travail Q3 2026 regional placement performance and verify compliance "
            "and governance for subsidy dossier FT-2026-8841 (Atelier Nordique SAS)."
        ),
        help="Investigation question to run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    return asyncio.run(_run_demo(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
