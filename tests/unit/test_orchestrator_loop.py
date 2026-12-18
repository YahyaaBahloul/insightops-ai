"""Unit tests proving bounded LangGraph self-correction, duplicate blocking, and termination."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError

from insightops.agents.tools import (
    DocumentSearchTool,
    SafeSQLTool,
    TableSchemaInfo,
    ToolRegistry,
)
from insightops.core.errors import ResourceValidationError
from insightops.domain import EpistemicStatus, EvidenceRef, EvidenceSourceType
from insightops.intelligence.llm import LLMMessage, LLMResponse, LLMUsage, StructuredResponse
from insightops.intelligence.llm.protocol import SchemaT
from insightops.orchestration import (
    DetectiveExtraction,
    DetectiveToolPlan,
    DocumentSearchCall,
    InvestigationOrchestrator,
    KGTraversalCall,
    ProposedClaim,
    ProposedNumericFact,
    SQLToolCall,
    SynthesisNarrative,
)


def _mock_sql_tool(rows: list[dict[str, Any]], source_id: str = "sql:query:111122223333") -> Any:
    ev = EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id=source_id,
        content_hash="a" * 64,
        row_digest="b" * 64,
        excerpt=f"SQL rows: {rows}",
    )
    fake_result = SimpleNamespace(
        row_count=len(rows),
        evidence_ref=ev,
        model_dump=lambda mode="json": {"rows": rows, "row_count": len(rows)},
    )
    return SimpleNamespace(
        name="sql_query",
        description="Read-only SQL tool",
        execute=AsyncMock(return_value=fake_result),
    )


class _ScriptedModelProvider:
    """Deterministic ModelProvider returning scripted plans, extractions, and narratives."""

    def __init__(
        self,
        *,
        plans: list[DetectiveToolPlan],
        extractions: list[DetectiveExtraction],
        synthesis: SynthesisNarrative,
    ) -> None:
        self._plans = plans
        self._extractions = extractions
        self._synthesis = synthesis
        self.plan_prompts: list[str] = []
        self.extract_prompts: list[str] = []

    @property
    def model_name(self) -> str:
        return "scripted-mock"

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
        usage = LLMUsage(model_name=self.model_name, latency_ms=5.0, json_valid=True)
        if response_schema is DetectiveToolPlan:
            self.plan_prompts.append(messages[-1].content)
            idx = min(len(self.plan_prompts) - 1, len(self._plans) - 1)
            parsed: BaseModel = self._plans[idx]
        elif response_schema is DetectiveExtraction:
            self.extract_prompts.append(messages[-1].content)
            idx = min(len(self.extract_prompts) - 1, len(self._extractions) - 1)
            parsed = self._extractions[idx]
        elif response_schema is SynthesisNarrative:
            parsed = self._synthesis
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


async def test_orchestrator_self_corrects_from_refuted_to_verified() -> None:
    """Iter 1 bad GP=22 -> Judge Counterexample + Z3 UNSAT -> Iter 2 fixes GP=18 -> VERIFIED."""
    sql_sid = "sql:query:111122223333"
    sql_tool = _mock_sql_tool(
        [{"entity": "EMEA", "revenue": 50.0, "cogs": 32.0, "gross_profit": 18.0}],
        source_id=sql_sid,
    )
    registry = ToolRegistry(sql_tool=cast(SafeSQLTool, sql_tool))

    provider = _ScriptedModelProvider(
        plans=[
            # Iter 1: run SQL query + intentional duplicate to prove fingerprint blocking
            DetectiveToolPlan(
                rationale="Fetch EMEA Q3 P&L figures.",
                sql_queries=[
                    SQLToolCall(sql="SELECT * FROM emea_pnl"),
                    SQLToolCall(sql="SELECT * FROM emea_pnl"),
                ],
            ),
            # Iter 2: no new tool calls needed after repair feedback
            DetectiveToolPlan(
                rationale="Recompute gross profit using Symbolic Judge counterexample.",
            ),
        ],
        extractions=[
            # Iter 1: erroneous gross_profit=22.0 (should be 50.0 - 32.0 = 18.0)
            DetectiveExtraction(
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="emea_rev",
                        metric="revenue",
                        value=50.0,
                        entity="EMEA",
                        period="2026-Q3",
                        unit="MUSD",
                        evidence_idx=0,
                    ),
                    ProposedNumericFact(
                        fact_id="emea_cogs",
                        metric="cogs",
                        value=32.0,
                        entity="EMEA",
                        period="2026-Q3",
                        unit="MUSD",
                        evidence_idx=0,
                    ),
                    ProposedNumericFact(
                        fact_id="emea_gp",
                        metric="gross_profit",
                        value=22.0,
                        entity="EMEA",
                        period="2026-Q3",
                        unit="MUSD",
                        evidence_idx=0,
                    ),
                ],
                claims=[
                    ProposedClaim(
                        statement="EMEA Q3 gross profit was $22.0M.",
                        confidence=0.8,
                        evidence_indices=[0],
                    )
                ],
                hypothesis_title="EMEA Q3 P&L Summary",
                hypothesis_description="Preliminary margin extraction.",
            ),
            # Iter 2: self-corrected gross_profit=18.0
            DetectiveExtraction(
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="emea_gp",
                        metric="gross_profit",
                        value=18.0,
                        entity="EMEA",
                        period="2026-Q3",
                        unit="MUSD",
                        evidence_idx=0,
                    ),
                ],
                claims=[
                    ProposedClaim(
                        statement="EMEA Q3 gross profit was $18.0M ($50.0M revenue - $32.0M COGS).",
                        confidence=0.98,
                        evidence_indices=[0],
                    )
                ],
                hypothesis_title="EMEA Q3 P&L Summary (Corrected)",
                hypothesis_description="Gross profit equals Revenue minus COGS ($18.0M).",
            ),
        ],
        synthesis=SynthesisNarrative(
            executive_summary="EMEA Q3 gross profit is verified at $18.0M after symbolic repair.",
            key_findings=["Revenue $50.0M - COGS $32.0M = Gross Profit $18.0M (VERIFIED)."],
        ),
    )

    orchestrator = InvestigationOrchestrator(
        provider=provider,
        tool_registry=registry,
        default_max_iterations=4,
    )
    report = await orchestrator.run("Verify EMEA Q3 gross profit.")

    assert report.final_verdict == EpistemicStatus.VERIFIED
    assert report.iterations_used == 2
    assert len(report.repair_feedback) >= 1
    assert any("18.0" in hint or "UNSAT" in hint for hint in report.repair_feedback)
    # Iteration 2 prompt received the Symbolic Judge repair hint
    assert "Symbolic Judge Repair Feedback" in provider.extract_prompts[1]
    assert "18.0" in provider.extract_prompts[1]
    # Duplicate SQL tool call was executed only once
    sql_tool.execute.assert_awaited_once()
    assert any(s.action == "tool_skipped_duplicate" for s in report.trace_steps)


async def test_orchestrator_budget_exhaustion_terminates_in_insufficient_evidence() -> None:
    """Budget exhaustion without reaching VERIFIED terminates in INSUFFICIENT_EVIDENCE."""
    sql_sid = "sql:query:aaaa1111bbbb"
    sql_tool = _mock_sql_tool([{"revenue": 50.0, "cogs": 32.0}], source_id=sql_sid)
    registry = ToolRegistry(sql_tool=cast(SafeSQLTool, sql_tool))

    stubborn_extraction = DetectiveExtraction(
        numeric_facts=[
            ProposedNumericFact(
                fact_id="r",
                metric="revenue",
                value=50.0,
                entity="EMEA",
                period="Q3",
                evidence_idx=0,
            ),
            ProposedNumericFact(
                fact_id="c",
                metric="cogs",
                value=32.0,
                entity="EMEA",
                period="Q3",
                evidence_idx=0,
            ),
            ProposedNumericFact(
                fact_id="g",
                metric="gross_profit",
                value=99.0,
                entity="EMEA",
                period="Q3",
                evidence_idx=0,
            ),
        ],
        claims=[
            ProposedClaim(
                statement="Gross profit is $99M.",
                confidence=0.9,
                evidence_indices=[0],
            )
        ],
    )
    provider = _ScriptedModelProvider(
        plans=[
            DetectiveToolPlan(
                rationale="Fetch data.",
                sql_queries=[SQLToolCall(sql="SELECT 1")],
            ),
            DetectiveToolPlan(rationale="Retry."),
        ],
        extractions=[stubborn_extraction, stubborn_extraction],
        synthesis=SynthesisNarrative(
            executive_summary="Unable to verify within iteration budget.",
            key_findings=["Arithmetic violation unresolved after 2 iterations."],
        ),
    )

    orchestrator = InvestigationOrchestrator(provider=provider, tool_registry=registry)
    report = await orchestrator.run("Verify EMEA Q3 margin.", max_iterations=2)

    assert report.iterations_used == 2
    assert report.final_verdict == EpistemicStatus.INSUFFICIENT_EVIDENCE
    assert len(report.counterexamples) >= 1


async def test_orchestrator_with_no_evidence_terminates_immediately_insufficient_evidence() -> None:
    """When zero grounded evidence is gathered, orchestrator stops cleanly in 1 iteration."""
    registry = ToolRegistry()
    provider = _ScriptedModelProvider(
        plans=[DetectiveToolPlan(rationale="No tools available.")],
        extractions=[
            DetectiveExtraction(
                claims=[
                    ProposedClaim(
                        statement="Ungrounded claim without sources.",
                        confidence=0.5,
                        evidence_indices=[],
                    )
                ]
            )
        ],
        synthesis=SynthesisNarrative(
            executive_summary="Insufficient evidence to conclude.",
            key_findings=[],
        ),
    )

    orchestrator = InvestigationOrchestrator(provider=provider, tool_registry=registry)
    report = await orchestrator.run("Is dossier eligible?", max_iterations=4)

    assert report.iterations_used == 1
    assert report.final_verdict == EpistemicStatus.INSUFFICIENT_EVIDENCE
    assert report.claims[0].status == EpistemicStatus.INSUFFICIENT_EVIDENCE


async def test_orchestrator_recovers_after_sql_error_uses_evidence_idx_and_dedups_refs() -> None:
    """Iter 1 SQL error -> INSUFFICIENT_EVIDENCE loops back -> Iter 2 recovers and dedups refs."""
    sql_ev = EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id="sql:query:abc123456789",
        content_hash="1" * 64,
        row_digest="2" * 64,
        excerpt="revenue=50, cogs=32, gross_profit=18",
    )
    # Two duplicate document citations with identical source_id/page/span (different content_hash)
    doc_ev_a = EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id="doc:decree.pdf",
        content_hash="3" * 64,
        page_number=1,
        char_start=0,
        char_end=120,
        excerpt="Decree cap 8000 EUR",
    )
    doc_ev_b = EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id="doc:decree.pdf",
        content_hash="4" * 64,
        page_number=1,
        char_start=0,
        char_end=120,
        excerpt="Decree cap 8000 EUR",
    )

    sql_calls = 0

    async def _sql_execute(sql: str, *, max_rows: int | None = None) -> Any:
        nonlocal sql_calls
        sql_calls += 1
        if "bad_table" in sql:
            raise ResourceValidationError('relation "bad_table" does not exist')
        return SimpleNamespace(
            row_count=1,
            evidence_ref=sql_ev,
            model_dump=lambda mode="json": {
                "rows": [{"revenue": 50.0, "cogs": 32.0, "gross_profit": 18.0}],
                "row_count": 1,
            },
        )

    async def _schema_catalog() -> list[TableSchemaInfo]:
        return [
            TableSchemaInfo(
                table_name="real_pnl_table",
                columns=(("revenue", "double precision"), ("cogs", "double precision")),
            )
        ]

    fake_sql_tool = SimpleNamespace(
        name="sql_query",
        description="Safe SQL",
        execute=_sql_execute,
        get_schema_catalog=_schema_catalog,
    )
    fake_doc_tool = SimpleNamespace(
        name="document_search",
        description="Hybrid search",
        search=AsyncMock(
            return_value=SimpleNamespace(
                hits=(
                    SimpleNamespace(text="Decree cap", evidence_ref=doc_ev_a),
                    SimpleNamespace(text="Decree cap", evidence_ref=doc_ev_b),
                ),
                evidence_refs=(doc_ev_a, doc_ev_b),
                model_dump=lambda mode="json": {
                    "hits": [
                        {"text": "Decree cap", "evidence_ref": doc_ev_a.model_dump(mode="json")},
                        {"text": "Decree cap", "evidence_ref": doc_ev_b.model_dump(mode="json")},
                    ]
                },
            )
        ),
    )

    registry = ToolRegistry(
        sql_tool=cast(SafeSQLTool, fake_sql_tool),
        retrieval_tool=cast(DocumentSearchTool, fake_doc_tool),
    )

    provider = _ScriptedModelProvider(
        plans=[
            # Iter 1: tries nonexistent table -> fails -> zero evidence
            DetectiveToolPlan(
                rationale="Query bad table.",
                sql_queries=[SQLToolCall(sql="SELECT * FROM bad_table")],
            ),
            # Iter 2: recovers using schema catalog + also searches documents
            DetectiveToolPlan(
                rationale="Use real_pnl_table from schema catalog and search decree.",
                sql_queries=[SQLToolCall(sql="SELECT * FROM real_pnl_table")],
                document_queries=[DocumentSearchCall(query="decree cap", top_k=2)],
            ),
        ],
        extractions=[
            DetectiveExtraction(),  # Iter 1: no facts after failed SQL
            DetectiveExtraction(
                # Iter 2: bind via short integer evidence_idx=0 & evidence_indices=[0, 1]
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="r1",
                        metric="revenue",
                        value=50.0,
                        entity="EMEA",
                        period="2026-Q3",
                        evidence_idx=0,
                    ),
                    ProposedNumericFact(
                        fact_id="c1",
                        metric="cogs",
                        value=32.0,
                        entity="EMEA",
                        period="2026-Q3",
                        evidence_idx=0,
                    ),
                    ProposedNumericFact(
                        fact_id="g1",
                        metric="gross_profit",
                        value=18.0,
                        entity="EMEA",
                        period="2026-Q3",
                        evidence_idx=0,
                    ),
                ],
                claims=[
                    ProposedClaim(
                        statement="EMEA gross profit verified at $18.0M per real_pnl_table.",
                        confidence=0.95,
                        evidence_indices=[0, 1],
                    )
                ],
                hypothesis_title="Verified EMEA P&L",
                hypothesis_description="Recovered after SQL schema correction.",
            ),
        ],
        synthesis=SynthesisNarrative(
            executive_summary="Recovered on iteration 2 and verified EMEA P&L.",
            key_findings=["Gross profit = $18.0M verified."],
        ),
    )

    orchestrator = InvestigationOrchestrator(provider=provider, tool_registry=registry)
    report = await orchestrator.run("Verify EMEA P&L and decree.", max_iterations=3)

    assert report.iterations_used == 2
    assert report.final_verdict == EpistemicStatus.VERIFIED
    # Live SQL schema catalog injected on iteration 1 planner prompt
    assert (
        "real_pnl_table(revenue: double precision, cogs: double precision)"
        in (provider.plan_prompts[0])
    )
    # Iteration 1 SQL error was captured into repair_feedback and injected into Iteration 2 prompt
    assert any("bad_table" in hint for hint in report.repair_feedback)
    assert "bad_table" in provider.plan_prompts[1]
    assert "document_search" in provider.plan_prompts[1]
    # Duplicate document citations were deduplicated cleanly: 1 SQL + 1 Document = 2 total refs
    assert len(report.evidence_refs) == 2
    doc_refs = [r for r in report.evidence_refs if r.source_type == EvidenceSourceType.DOCUMENT]
    assert len(doc_refs) == 1


async def test_partial_tool_failure_can_never_certify_verified() -> None:
    """Epistemic Coverage Gate blocks false-positive VERIFIED when any planned modality fails."""
    doc_ev = EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id="doc:decree.pdf",
        content_hash="7" * 64,
        page_number=1,
        char_start=0,
        char_end=80,
        excerpt="Annual cap is 8000 EUR.",
    )

    async def _always_fail_sql(sql: str, *, max_rows: int | None = None) -> Any:
        raise ResourceValidationError('relation "missing_table" does not exist')

    fake_sql_tool = SimpleNamespace(
        name="sql_query",
        description="Safe SQL",
        execute=_always_fail_sql,
    )
    fake_doc_tool = SimpleNamespace(
        name="document_search",
        description="Hybrid search",
        search=AsyncMock(
            return_value=SimpleNamespace(
                hits=(SimpleNamespace(text="Annual cap is 8000 EUR.", evidence_ref=doc_ev),),
                evidence_refs=(doc_ev,),
                model_dump=lambda mode="json": {
                    "hits": [
                        {
                            "text": "Annual cap is 8000 EUR.",
                            "evidence_ref": doc_ev.model_dump(mode="json"),
                        }
                    ]
                },
            )
        ),
    )
    registry = ToolRegistry(
        sql_tool=cast(SafeSQLTool, fake_sql_tool),
        retrieval_tool=cast(DocumentSearchTool, fake_doc_tool),
    )

    # Even though document_search succeeds and emits a grounded claim with no contradiction,
    # sql_query fails on every attempt -> MUST loop to max_iterations and downgrade to
    # INSUFFICIENT_EVIDENCE (never false-positive VERIFIED!).
    provider = _ScriptedModelProvider(
        plans=[
            DetectiveToolPlan(
                rationale="Try SQL and doc search.",
                sql_queries=[SQLToolCall(sql="SELECT * FROM missing_table")],
                document_queries=[DocumentSearchCall(query="cap 8000", top_k=2)],
            ),
            DetectiveToolPlan(
                rationale="Retry SQL with another bad table.",
                sql_queries=[SQLToolCall(sql="SELECT * FROM missing_table_2")],
            ),
        ],
        extractions=[
            DetectiveExtraction(
                claims=[
                    ProposedClaim(
                        statement="Decree sets annual cap at 8000 EUR.",
                        confidence=0.95,
                        evidence_indices=[0],
                    )
                ]
            ),
            DetectiveExtraction(
                claims=[
                    ProposedClaim(
                        statement="Decree sets annual cap at 8000 EUR.",
                        confidence=0.95,
                        evidence_indices=[0],
                    )
                ]
            ),
        ],
        synthesis=SynthesisNarrative(
            executive_summary="SQL modality failed; cannot verify full compliance.",
            key_findings=["Epistemic Coverage Gate downgraded verdict to INSUFFICIENT_EVIDENCE."],
        ),
    )

    orchestrator = InvestigationOrchestrator(provider=provider, tool_registry=registry)
    report = await orchestrator.run("Verify full subsidy compliance.", max_iterations=2)

    assert report.iterations_used == 2
    assert report.final_verdict == EpistemicStatus.INSUFFICIENT_EVIDENCE
    assert report.verification_report is not None
    assert any(
        v.rule_name == "epistemic_tool_coverage_gate" for v in report.verification_report.violations
    )
    assert any("missing_table" in hint for hint in report.repair_feedback)
    # Also verify KGTraversalCall rejects blank entity_query at Pydantic validation boundary
    with pytest.raises(ValidationError):
        KGTraversalCall(entity_query="   ")


async def test_cegar_loop_repairs_ungrounded_claim_when_evidence_pool_exists() -> None:
    """When Iteration 1 leaves a claim ungrounded despite gathered evidence, CEGAR repairs it."""
    sql_sid = "sql:query:cc0111223344"
    sql_tool = _mock_sql_tool(
        [{"dossier_id": "D-1", "disbursed_eur": 6000.0}],
        source_id=sql_sid,
    )
    registry = ToolRegistry(sql_tool=cast(SafeSQLTool, sql_tool))

    provider = _ScriptedModelProvider(
        plans=[
            DetectiveToolPlan(
                rationale="Fetch compliant disbursement.",
                sql_queries=[SQLToolCall(sql="SELECT * FROM grants LIMIT 50")],
            ),
            DetectiveToolPlan(rationale="No new tool calls; repair missing claim citation."),
        ],
        extractions=[
            # Iter 1: accidentally leaves evidence_indices=[] on Claim 1 -> epistemic violation
            DetectiveExtraction(
                numeric_facts=[
                    ProposedNumericFact(
                        fact_id="f1",
                        metric="disbursed_eur",
                        value=6000.0,
                        entity="D-1",
                        period="2026",
                        evidence_idx=0,
                    )
                ],
                claims=[
                    ProposedClaim(
                        statement="Dossier D-1 disbursed 6000.0 EUR.",
                        confidence=0.95,
                        evidence_indices=[],
                    )
                ],
            ),
            # Iter 2: attaches evidence_indices=[0] after repair feedback -> VERIFIED!
            DetectiveExtraction(
                claims=[
                    ProposedClaim(
                        statement="Dossier D-1 disbursed 6000.0 EUR.",
                        confidence=0.95,
                        evidence_indices=[0],
                    )
                ],
            ),
        ],
        synthesis=SynthesisNarrative(
            executive_summary="Dossier D-1 verified after CEGAR citation repair.",
            key_findings=["Disbursement of 6000.0 EUR is grounded and verified."],
        ),
    )

    orchestrator = InvestigationOrchestrator(provider=provider, tool_registry=registry)
    report = await orchestrator.run("Verify D-1 compliance.", max_iterations=3)

    assert report.iterations_used == 2
    assert report.final_verdict == EpistemicStatus.VERIFIED
    assert any("zero EvidenceRef citations" in hint for hint in report.repair_feedback)
    assert '"evidence_indices": [0]' in provider.extract_prompts[0]
