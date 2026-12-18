"""Three fair, controlled ablation arms sharing the exact same local ModelProvider."""

import json
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evaluation.metrics import (
    ArmRunResult,
    ClaimAuditRecord,
    audit_claim_source_grounding,
)
from evaluation.scenarios import AnomalyType, BenchmarkScenario
from insightops.agents.tools import (
    DocumentSearchTool,
    KnowledgeGraphTool,
    SafeSQLTool,
    ToolCallRequest,
    ToolExecutionRecord,
    ToolRegistry,
)
from insightops.core.system import collect_raw_memory_snapshot
from insightops.domain.epistemic import EpistemicStatus
from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.llm import (
    LLMMessage,
    LLMResponse,
    LLMUsage,
    ModelProvider,
    StructuredResponse,
)
from insightops.intelligence.llm.protocol import SchemaT
from insightops.intelligence.symbolic import VerificationReport
from insightops.orchestration import (
    DetectiveToolPlan,
    InvestigationOrchestrator,
)


class DirectClaim(BaseModel):
    """Single factual claim emitted by llm_only arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=1, max_length=1000)


class DirectAdjudicationOutput(BaseModel):
    """Structured output schema for the fair llm_only baseline arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: EpistemicStatus = Field(
        description=(
            "VERIFIED if all evidence is consistent and compliant; REFUTED if an alleged claim "
            "or compliance check is disproved (e.g. Simpson's paradox, temporal inversion, "
            "conflict of interest, or supply-chain disruption); CONTRADICTED if two sources "
            "directly contradict each other (e.g. SQL ledger vs policy document); "
            "INSUFFICIENT_EVIDENCE if required documents or records are missing."
        )
    )
    detected_anomalies: list[AnomalyType] = Field(
        default_factory=list,
        description=(
            "REQUIRED non-empty list of every matching anomaly label whenever verdict is "
            "REFUTED or CONTRADICTED (chosen from: simpsons_paradox, policy_violation, "
            "cross_source_contradiction, z3_unsat_core, temporal_inversion, "
            "datalog_conflict_of_interest, datalog_supply_chain_risk). Empty [] ONLY for "
            "VERIFIED or INSUFFICIENT_EVIDENCE."
        ),
    )
    executive_summary: str = Field(min_length=1, max_length=2500)
    claims: list[DirectClaim] = Field(default_factory=list)


class IndexedClaim(BaseModel):
    """Single factual claim emitted by rag_sql_no_judge referencing Retrieved Evidence Catalog."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=1, max_length=1000)
    evidence_indices: list[int] = Field(
        default_factory=list,
        description="List of 0-based integer indices from Retrieved Evidence Catalog.",
    )


class RagNoJudgeOutput(BaseModel):
    """Structured adjudication output for rag_sql_no_judge (no Symbolic Judge)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: EpistemicStatus = Field(
        description=(
            "VERIFIED if all evidence is consistent and compliant; REFUTED if an alleged claim "
            "or compliance check is disproved; CONTRADICTED if two sources directly conflict; "
            "INSUFFICIENT_EVIDENCE if required documents or records are missing."
        )
    )
    detected_anomalies: list[AnomalyType] = Field(
        default_factory=list,
        description=(
            "REQUIRED non-empty list of every matching anomaly label whenever verdict is "
            "REFUTED or CONTRADICTED (chosen from: simpsons_paradox, policy_violation, "
            "cross_source_contradiction, z3_unsat_core, temporal_inversion, "
            "datalog_conflict_of_interest, datalog_supply_chain_risk). Empty [] ONLY for "
            "VERIFIED or INSUFFICIENT_EVIDENCE."
        ),
    )
    executive_summary: str = Field(min_length=1, max_length=2500)
    claims: list[IndexedClaim] = Field(default_factory=list)


class TelemetryModelProvider:
    """Transparent ModelProvider wrapper accumulating exact per-run token & speed telemetry."""

    def __init__(self, inner: ModelProvider) -> None:
        self._inner = inner
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_latency_ms = 0.0
        self._tps_samples: list[float] = []

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def reset_telemetry(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_latency_ms = 0.0
        self._tps_samples.clear()

    @property
    def avg_tokens_per_sec(self) -> float:
        if self._tps_samples:
            return round(sum(self._tps_samples) / len(self._tps_samples), 2)
        if self.completion_tokens > 0 and self.llm_latency_ms > 0.0:
            return round(self.completion_tokens / (self.llm_latency_ms / 1000.0), 2)
        return 0.0

    def _record_usage(self, usage: LLMUsage) -> None:
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.llm_latency_ms += usage.latency_ms
        if usage.tokens_per_sec > 0.0:
            self._tps_samples.append(usage.tokens_per_sec)

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        resp = await self._inner.generate_text(
            messages,
            model=model,
            temperature=temperature,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )
        self._record_usage(resp.usage)
        return resp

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
        resp = await self._inner.generate_structured(
            messages,
            response_schema,
            model=model,
            temperature=temperature,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )
        self._record_usage(resp.usage)
        return resp

    async def flush_model(self, *, model: str | None = None) -> None:
        await self._inner.flush_model(model=model)

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        return await self._inner.check_health(timeout_seconds=timeout_seconds)

    async def close(self) -> None:
        await self._inner.close()


class RecordingToolRegistry(ToolRegistry):
    """ToolRegistry subclass capturing raw retrieved payloads per source_id for grounding audits."""

    def __init__(
        self,
        *,
        sql_tool: SafeSQLTool | None = None,
        retrieval_tool: DocumentSearchTool | None = None,
        kg_tool: KnowledgeGraphTool | None = None,
    ) -> None:
        super().__init__(sql_tool=sql_tool, retrieval_tool=retrieval_tool, kg_tool=kg_tool)
        self.source_corpus: dict[str, str] = {}
        self.executed_records: list[ToolExecutionRecord] = []

    async def execute(
        self,
        request: ToolCallRequest,
        *,
        seen_fingerprints: set[str],
    ) -> ToolExecutionRecord:
        rec = await super().execute(request, seen_fingerprints=seen_fingerprints)
        self.executed_records.append(rec)
        if rec.success:
            _index_record_into_corpus(rec, self.source_corpus)
        return rec


def _index_record_into_corpus(rec: ToolExecutionRecord, corpus: dict[str, str]) -> None:
    """Serialize exact retrieved SQL rows, document chunks, and KG edges into source_corpus."""
    if rec.tool_name == "sql_query":
        rows_text = json.dumps(rec.payload.get("rows", []), ensure_ascii=False)
        for ref in rec.evidence_refs:
            prev = corpus.get(ref.source_id, "")
            corpus[ref.source_id] = f"{prev}\n{rows_text}".strip()
    elif rec.tool_name == "document_search":
        for hit in rec.payload.get("hits", []):
            ev = hit.get("evidence_ref", {})
            sid = str(ev.get("source_id", ""))
            txt = str(hit.get("text", ""))
            if sid and txt:
                prev = corpus.get(sid, "")
                if txt not in prev:
                    corpus[sid] = f"{prev}\n{txt}".strip()
    elif rec.tool_name == "kg_traverse":
        kg_blob = json.dumps(
            {
                "matched_nodes": rec.payload.get("matched_nodes", []),
                "edges": rec.payload.get("edges", []),
                "paths": rec.payload.get("paths", []),
            },
            ensure_ascii=False,
        )
        for ref in rec.evidence_refs:
            prev = corpus.get(ref.source_id, "")
            corpus[ref.source_id] = f"{prev}\n{kg_blob}".strip()


def _dedup_evidence(refs: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    seen: set[tuple[str, str, str, int | None, int | None, int | None]] = set()
    out: list[EvidenceRef] = []
    for ref in refs:
        key = (
            ref.source_type.value,
            ref.source_id,
            ref.content_hash,
            ref.page_number,
            ref.char_start,
            ref.char_end,
        )
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return tuple(out)


def map_verification_to_anomalies(
    verification: VerificationReport | None,
) -> tuple[AnomalyType, ...]:
    """Deterministically map Symbolic Judge findings into canonical benchmark AnomalyTypes."""
    if verification is None:
        return ()
    detected: list[AnomalyType] = []

    def _add(anom: AnomalyType) -> None:
        if anom not in detected:
            detected.append(anom)

    for finding in (*verification.violations, *verification.warnings):
        name = finding.rule_name
        if name == "accounting_simpsons_paradox_mix_shift":
            _add(AnomalyType.SIMPSONS_PARADOX)
        elif name.startswith("policy_"):
            _add(AnomalyType.POLICY_VIOLATION)
        elif name.startswith("epistemic_cross_source_"):
            _add(AnomalyType.CROSS_SOURCE_CONTRADICTION)
        elif name.endswith("_unsat_core"):
            _add(AnomalyType.Z3_UNSAT_CORE)
        elif name == "temporal_causal_precedence":
            _add(AnomalyType.TEMPORAL_INVERSION)
        elif name == "datalog_conflict_of_interest":
            _add(AnomalyType.DATALOG_CONFLICT_OF_INTEREST)
        elif name == "datalog_supply_chain_risk":
            _add(AnomalyType.DATALOG_SUPPLY_CHAIN_RISK)

    if verification.contradictions:
        _add(AnomalyType.CROSS_SOURCE_CONTRADICTION)

    return tuple(detected)


def _capture_memory_snapshot() -> tuple[float, float]:
    """Return (process_rss_mb, system_swap_used_mb)."""
    snap = collect_raw_memory_snapshot()
    return snap.process_rss_mib, snap.swap_used_mib


_VERDICT_AND_ANOMALY_GUIDE = (
    "Epistemic Verdicts:\n"
    "- VERIFIED: ALL required evidence is present, consistent across sources, and compliant.\n"
    "- REFUTED: A claimed hypothesis/attestation is disproved by grounded data (e.g., Simpson's "
    "Paradox mix-shift reversal, temporal precedence inversion where t_cause > t_effect, "
    "3-hop conflict of interest, or transitive supply-chain disruption impact).\n"
    "- CONTRADICTED: Two distinct sources directly contradict each other (e.g., SQL ledger "
    "exceeds a signed PDF decree/contract cap or reports a conflicting contract/approval status).\n"
    "- INSUFFICIENT_EVIDENCE: Required policy documents, financial ledger rows, or entity records "
    "are missing so verification is impossible.\n"
    "Allowed anomaly labels: simpsons_paradox, policy_violation, cross_source_contradiction, "
    "z3_unsat_core, temporal_inversion, datalog_conflict_of_interest, datalog_supply_chain_risk.\n"
    "IMPORTANT: Whenever verdict is REFUTED or CONTRADICTED, populate `detected_anomalies` with "
    'every applicable label above (e.g. `["simpsons_paradox"]`, `["temporal_inversion"]`, '
    '`["policy_violation", "cross_source_contradiction"]`, '
    '`["datalog_conflict_of_interest"]`, or `["datalog_supply_chain_risk"]`). '
    "Leave `detected_anomalies` empty `[]` ONLY when verdict is VERIFIED or INSUFFICIENT_EVIDENCE."
)


async def run_llm_only_arm(
    scenario: BenchmarkScenario,
    provider: ModelProvider,
) -> ArmRunResult:
    """Arm 1 (llm_only): Single-pass LLM reasoning from fair plain-text context, zero tools."""
    tel = TelemetryModelProvider(provider)
    rss_before, swap_before = _capture_memory_snapshot()
    t0 = time.perf_counter()

    messages = [
        LLMMessage(
            role="system",
            content=(
                "You are a rigorous enterprise and public-sector audit analyst. Carefully check "
                "all numbers, rates, segment vs aggregate trends (Simpson's Paradox), policy "
                "ceilings, timestamps (t_cause <= t_effect), entity governance/supply chains, "
                "and evidence completeness.\n"
                f"{_VERDICT_AND_ANOMALY_GUIDE}\n"
                "Return concise, strictly grounded claims and never fabricate missing data."
            ),
        ),
        LLMMessage(
            role="user",
            content=(
                f"Audit Question:\n{scenario.question}\n\n"
                f"Briefing Context:\n{scenario.llm_only_context}\n\n"
                "Return a DirectAdjudicationOutput JSON."
            ),
        ),
    ]

    error_msg: str | None = None
    predicted = EpistemicStatus.INSUFFICIENT_EVIDENCE
    detected_anomalies: tuple[AnomalyType, ...] = ()
    summary = ""
    audited_claims: list[ClaimAuditRecord] = []

    try:
        resp = await tel.generate_structured(
            messages,
            DirectAdjudicationOutput,
            temperature=0.0,
            max_tokens=1024,
            max_retries=2,
        )
        parsed = resp.parsed
        predicted = parsed.verdict
        detected_anomalies = tuple(dict.fromkeys(parsed.detected_anomalies))
        summary = parsed.executive_summary
        for c in parsed.claims:
            audited_claims.append(
                audit_claim_source_grounding(
                    c.statement,
                    cited_evidence_refs=(),
                    source_corpus={},
                    fallback_context=scenario.llm_only_context,
                )
            )
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rss_after, swap_after = _capture_memory_snapshot()

    return ArmRunResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        domain=scenario.domain,
        arm="llm_only",
        model_name=tel.model_name,
        expected_verdict=scenario.expected_verdict,
        predicted_verdict=predicted,
        expected_anomalies=scenario.expected_anomalies,
        detected_anomalies=detected_anomalies,
        claims=tuple(audited_claims),
        evidence_refs=(),
        executive_summary=summary,
        iterations_used=1,
        tool_calls_count=0,
        tool_errors_count=0,
        latency_ms=latency_ms,
        tokens_per_sec=tel.avg_tokens_per_sec,
        prompt_tokens=tel.prompt_tokens,
        completion_tokens=tel.completion_tokens,
        rss_before_mb=rss_before,
        rss_after_mb=rss_after,
        peak_rss_mb=max(rss_before, rss_after),
        swap_before_mb=swap_before,
        swap_after_mb=swap_after,
        swap_delta_mb=round(swap_after - swap_before, 2),
        error=error_msg,
    )


async def run_rag_sql_no_judge_arm(
    scenario: BenchmarkScenario,
    provider: ModelProvider,
    *,
    sql_tool: SafeSQLTool,
    retrieval_tool: DocumentSearchTool,
    kg_tool: KnowledgeGraphTool,
) -> ArmRunResult:
    """Arm 2 (rag_sql_no_judge): Full SQL/RAG/KG tools + fair LLM adjudicator, NO Symbolic Judge."""
    tel = TelemetryModelProvider(provider)
    registry = RecordingToolRegistry(
        sql_tool=sql_tool,
        retrieval_tool=retrieval_tool,
        kg_tool=kg_tool,
    )
    rss_before, swap_before = _capture_memory_snapshot()
    t0 = time.perf_counter()

    error_msg: str | None = None
    predicted = EpistemicStatus.INSUFFICIENT_EVIDENCE
    detected_anomalies: tuple[AnomalyType, ...] = ()
    summary = ""
    audited_claims: list[ClaimAuditRecord] = []
    deduped_refs: tuple[EvidenceRef, ...] = ()
    tool_calls = 0
    tool_errors = 0

    try:
        sql_schema_catalog = await registry.get_sql_schema_summary()
        kg_entity_catalog = await registry.get_kg_catalog_summary()
        tool_catalog = ", ".join(
            f"{spec['tool_name']}: {spec['description']}" for spec in registry.describe_tools()
        )

        plan_messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are the Neural Detective planner. Be concise.\n"
                    "Return JSON with three typed lists: `sql_queries`, `document_queries`, "
                    "`kg_queries`:\n"
                    "1. `sql_queries`: Query EACH relevant table SEPARATELY using simple "
                    "`SELECT * FROM <exact_table_name> LIMIT 50` WITHOUT `WHERE` clauses on "
                    "time/period columns so you retrieve ALL periods and rows. NEVER invent "
                    "table names.\n"
                    "2. `document_queries`: Short 3-10 word keyword queries for policies, "
                    "decrees, contracts, or memos.\n"
                    "3. `kg_queries`: Use an EXACT short entity name (2-5 words) from the Live "
                    "KG Entity Catalog below (leave empty [] if catalog shows None).\n"
                    f"Available tools: {tool_catalog}"
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Investigation Question: {scenario.question}\n"
                    f"Live PostgreSQL Schema Catalog:\n{sql_schema_catalog}\n"
                    f"Live Knowledge Graph Entities: {kg_entity_catalog}\n\n"
                    "Return a concise DetectiveToolPlan JSON."
                ),
            ),
        ]

        plan_resp = await tel.generate_structured(
            plan_messages,
            DetectiveToolPlan,
            temperature=0.0,
            max_tokens=1024,
            max_retries=2,
        )
        plan = plan_resp.parsed

        seen_fps: set[str] = set()
        requests: list[ToolCallRequest] = []
        for sc in plan.sql_queries:
            requests.append(ToolCallRequest(tool_name="sql_query", args={"sql": sc.sql}))
        for dc in plan.document_queries:
            requests.append(
                ToolCallRequest(
                    tool_name="document_search",
                    args={"query": dc.query, "top_k": dc.top_k},
                )
            )
        for kc in plan.kg_queries:
            kg_args: dict[str, Any] = {
                "entity_query": kc.entity_query,
                "max_hops": kc.max_hops,
                # Strictly disable Symbolic Datalog engine in the no-judge ablation arm
                "check_conflicts": False,
            }
            if kc.target_query:
                kg_args["target_query"] = kc.target_query
            requests.append(ToolCallRequest(tool_name="kg_traverse", args=kg_args))

        evidence_pool: list[EvidenceRef] = []
        succeeded_records: list[ToolExecutionRecord] = []
        for req in requests:
            rec = await registry.execute(req, seen_fingerprints=seen_fps)
            tool_calls += 1
            if not rec.success and not rec.skipped_duplicate:
                tool_errors += 1
            evidence_pool.extend(rec.evidence_refs)
            if rec.success:
                succeeded_records.append(rec)

        deduped_refs = _dedup_evidence(evidence_pool)
        ref_key_to_idx: dict[tuple[str, str, str, int | None, int | None, int | None], int] = {
            (
                ref.source_type.value,
                ref.source_id,
                ref.content_hash,
                ref.page_number,
                ref.char_start,
                ref.char_end,
            ): idx
            for idx, ref in enumerate(deduped_refs)
        }

        def _rec_ev_indices(rec: ToolExecutionRecord) -> list[int]:
            idxs: list[int] = []
            for ref in rec.evidence_refs:
                key = (
                    ref.source_type.value,
                    ref.source_id,
                    ref.content_hash,
                    ref.page_number,
                    ref.char_start,
                    ref.char_end,
                )
                val = ref_key_to_idx.get(key)
                if val is not None and val not in idxs:
                    idxs.append(val)
            return idxs

        tool_digest: list[dict[str, Any]] = [
            {
                "tool": rec.tool_name,
                "evidence_indices": _rec_ev_indices(rec),
                "summary": rec.summary,
                "rows": rec.payload.get("rows", [])[:20] if rec.tool_name == "sql_query" else None,
                "hits": [
                    {
                        "source_id": h.get("evidence_ref", {}).get("source_id"),
                        "page": h.get("evidence_ref", {}).get("page_number"),
                        "text": str(h.get("text", ""))[:400],
                    }
                    for h in rec.payload.get("hits", [])[:5]
                ]
                if rec.tool_name == "document_search"
                else None,
                "kg_matched": rec.payload.get("matched_nodes", [])
                if rec.tool_name == "kg_traverse"
                else None,
                "kg_edges": rec.payload.get("edges", [])[:15]
                if rec.tool_name == "kg_traverse"
                else None,
                "kg_paths": rec.payload.get("paths", [])[:10]
                if rec.tool_name == "kg_traverse"
                else None,
            }
            for rec in succeeded_records
        ]
        evidence_catalog = [
            {
                "evidence_idx": idx,
                "source_id": ref.source_id,
                "source_type": ref.source_type.value,
                "page_number": ref.page_number,
                "excerpt": (ref.excerpt or "")[:350],
            }
            for idx, ref in enumerate(deduped_refs)
        ]

        adjudicate_messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are an enterprise audit analyst adjudicating an investigation strictly "
                    "from the retrieved SQL rows, document excerpts, and Knowledge Graph edges. "
                    "Carefully check segment vs aggregate rates (Simpson's Paradox), policy "
                    "ceilings, event timestamps (t_cause <= t_effect), multi-hop KG conflicts "
                    "or supply-chain disruptions, and whether required evidence is missing.\n"
                    f"{_VERDICT_AND_ANOMALY_GUIDE}\n"
                    "Cite exact 0-based `evidence_indices` from the Retrieved Evidence Catalog "
                    "on every claim. Never fabricate data absent from retrieved outputs."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Question: {scenario.question}\n"
                    f"Retrieved Evidence Catalog:\n"
                    f"{json.dumps(evidence_catalog, ensure_ascii=False)}\n"
                    f"Retrieved Tool Outputs:\n"
                    f"{json.dumps(tool_digest, ensure_ascii=False)}\n\n"
                    "Return a RagNoJudgeOutput JSON."
                ),
            ),
        ]

        adj_resp = await tel.generate_structured(
            adjudicate_messages,
            RagNoJudgeOutput,
            temperature=0.0,
            max_tokens=1400,
            max_retries=2,
        )
        parsed = adj_resp.parsed
        predicted = parsed.verdict
        detected_anomalies = tuple(dict.fromkeys(parsed.detected_anomalies))
        summary = parsed.executive_summary

        for claim in parsed.claims:
            cited_refs = tuple(
                deduped_refs[i] for i in claim.evidence_indices if 0 <= i < len(deduped_refs)
            )
            audited_claims.append(
                audit_claim_source_grounding(
                    claim.statement,
                    cited_evidence_refs=cited_refs,
                    source_corpus=registry.source_corpus,
                )
            )
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rss_after, swap_after = _capture_memory_snapshot()

    return ArmRunResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        domain=scenario.domain,
        arm="rag_sql_no_judge",
        model_name=tel.model_name,
        expected_verdict=scenario.expected_verdict,
        predicted_verdict=predicted,
        expected_anomalies=scenario.expected_anomalies,
        detected_anomalies=detected_anomalies,
        claims=tuple(audited_claims),
        evidence_refs=deduped_refs,
        executive_summary=summary,
        iterations_used=1,
        tool_calls_count=tool_calls,
        tool_errors_count=tool_errors,
        latency_ms=latency_ms,
        tokens_per_sec=tel.avg_tokens_per_sec,
        prompt_tokens=tel.prompt_tokens,
        completion_tokens=tel.completion_tokens,
        rss_before_mb=rss_before,
        rss_after_mb=rss_after,
        peak_rss_mb=max(rss_before, rss_after),
        swap_before_mb=swap_before,
        swap_after_mb=swap_after,
        swap_delta_mb=round(swap_after - swap_before, 2),
        error=error_msg,
    )


async def run_neuro_symbolic_full_arm(
    scenario: BenchmarkScenario,
    provider: ModelProvider,
    *,
    sql_tool: SafeSQLTool,
    retrieval_tool: DocumentSearchTool,
    kg_tool: KnowledgeGraphTool,
    max_iterations: int = 3,
) -> ArmRunResult:
    """Arm 3 (neuro_symbolic_full): Full InvestigationOrchestrator + Symbolic Judge + CEGAR."""
    tel = TelemetryModelProvider(provider)
    registry = RecordingToolRegistry(
        sql_tool=sql_tool,
        retrieval_tool=retrieval_tool,
        kg_tool=kg_tool,
    )
    orchestrator = InvestigationOrchestrator(
        provider=tel,
        tool_registry=registry,
        default_max_iterations=max_iterations,
    )

    rss_before, swap_before = _capture_memory_snapshot()
    t0 = time.perf_counter()

    error_msg: str | None = None
    predicted = EpistemicStatus.INSUFFICIENT_EVIDENCE
    detected_anomalies: tuple[AnomalyType, ...] = ()
    summary = ""
    audited_claims: list[ClaimAuditRecord] = []
    evidence_refs: tuple[EvidenceRef, ...] = ()
    iterations_used = 0

    try:
        report = await orchestrator.run(scenario.question, max_iterations=max_iterations)
        predicted = report.final_verdict
        detected_anomalies = map_verification_to_anomalies(report.verification_report)
        summary = report.executive_summary
        evidence_refs = report.evidence_refs
        iterations_used = report.iterations_used

        # Attach deterministic single-source symbolic outputs (e.g. mix-shift rate_effect /
        # mix_effect) strictly to the exact source_id(s) backing that single-source finding;
        # never smear cross-source numbers across unrelated EvidenceRefs.
        audited_corpus = dict(registry.source_corpus)
        if report.verification_report is not None:
            for finding in (
                *report.verification_report.passed_checks,
                *report.verification_report.violations,
                *report.verification_report.warnings,
            ):
                finding_sids = {r.source_id for r in finding.evidence}
                if len(finding_sids) == 1:
                    only_sid = next(iter(finding_sids))
                    if only_sid in audited_corpus:
                        audited_corpus[only_sid] = f"{audited_corpus[only_sid]}\n{finding.summary}"

        for claim in report.claims:
            audited_claims.append(
                audit_claim_source_grounding(
                    claim.statement,
                    cited_evidence_refs=claim.evidence,
                    source_corpus=audited_corpus,
                )
            )
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rss_after, swap_after = _capture_memory_snapshot()

    tool_calls = len(registry.executed_records)
    tool_errors = sum(
        1 for rec in registry.executed_records if not rec.success and not rec.skipped_duplicate
    )

    return ArmRunResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        domain=scenario.domain,
        arm="neuro_symbolic_full",
        model_name=tel.model_name,
        expected_verdict=scenario.expected_verdict,
        predicted_verdict=predicted,
        expected_anomalies=scenario.expected_anomalies,
        detected_anomalies=detected_anomalies,
        claims=tuple(audited_claims),
        evidence_refs=evidence_refs,
        executive_summary=summary,
        iterations_used=iterations_used,
        tool_calls_count=tool_calls,
        tool_errors_count=tool_errors,
        latency_ms=latency_ms,
        tokens_per_sec=tel.avg_tokens_per_sec,
        prompt_tokens=tel.prompt_tokens,
        completion_tokens=tel.completion_tokens,
        rss_before_mb=rss_before,
        rss_after_mb=rss_after,
        peak_rss_mb=max(rss_before, rss_after),
        swap_before_mb=swap_before,
        swap_after_mb=swap_after,
        swap_delta_mb=round(swap_after - swap_before, 2),
        error=error_msg,
    )
