"""Bounded Neuro-Symbolic LangGraph StateGraph orchestrating Detective -> Judge -> Synthesis."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from insightops.agents.tools.registry import (
    ToolCallRequest,
    ToolExecutionRecord,
    ToolName,
    ToolRegistry,
)
from insightops.agents.tools.sql_tool import find_single_period_filter_gap
from insightops.core.logging import get_logger
from insightops.domain.epistemic import Claim, EpistemicStatus, Hypothesis
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.intelligence.llm import LLMMessage, ModelProvider
from insightops.intelligence.symbolic import (
    DEFAULT_CONFLICT_OF_INTEREST_RULES,
    DEFAULT_SUPPLY_CHAIN_RULES,
    CounterexampleWitness,
    NumericFact,
    PolicyRule,
    RelationalFact,
    SegmentPeriodPerformance,
    SymbolicVerificationEngine,
    TemporalEvent,
    VerificationFinding,
    VerificationLayer,
    VerificationSeverity,
    infer_mix_shift_segments_from_rows,
    infer_temporal_events_from_rows,
)
from insightops.orchestration.state import (
    AuditTraceStep,
    DetectiveExtraction,
    DetectiveToolPlan,
    InvestigationReport,
    InvestigationState,
    SynthesisNarrative,
)

logger = get_logger(__name__)


_GROUNDED_REFUTATION_PREFIXES: tuple[str, ...] = (
    "accounting_simpsons_paradox_mix_shift",
    "temporal_causal_precedence",
    "datalog_",
    "policy_",
)


def _is_grounded_world_refutation(finding: VerificationFinding) -> bool:
    """True for irreducible symbolic refutations proved directly from tool evidence."""
    return any(finding.rule_name.startswith(prefix) for prefix in _GROUNDED_REFUTATION_PREFIXES)


def _tool_returned_substantive_data(rec: ToolExecutionRecord) -> bool:
    """Check whether a successful tool call actually retrieved non-empty evidence."""
    if not rec.success:
        return False
    if rec.tool_name == "sql_query":
        return int(rec.payload.get("row_count", 0)) > 0
    if rec.tool_name == "document_search":
        hits = rec.payload.get("hits", [])
        return isinstance(hits, list) and len(hits) > 0
    matched = rec.payload.get("matched_nodes", [])
    edges = rec.payload.get("edges", [])
    return (isinstance(matched, list) and len(matched) > 0) or (
        isinstance(edges, list) and len(edges) > 0
    )


def _expand_tool_plan(plan: DetectiveToolPlan) -> list[ToolCallRequest]:
    """Expand explicit typed SQL, document search, and KG lists into ToolCallRequests."""
    requests: list[ToolCallRequest] = []
    for sql_call in plan.sql_queries:
        requests.append(ToolCallRequest(tool_name="sql_query", args={"sql": sql_call.sql}))
    for doc_call in plan.document_queries:
        requests.append(
            ToolCallRequest(
                tool_name="document_search",
                args={"query": doc_call.query, "top_k": doc_call.top_k},
            )
        )
    for kg_call in plan.kg_queries:
        kg_args: dict[str, Any] = {
            "entity_query": kg_call.entity_query,
            "max_hops": kg_call.max_hops,
            "check_conflicts": True,
        }
        if kg_call.target_query:
            kg_args["target_query"] = kg_call.target_query
        requests.append(ToolCallRequest(tool_name="kg_traverse", args=kg_args))
    return requests


def _dedup_evidence(refs: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    """Deduplicate EvidenceRefs by canonical citation identity (source, page, span, digest)."""
    seen: set[tuple[str, str, int | None, int | None, int | None, str | None]] = set()
    out: list[EvidenceRef] = []
    for ref in refs:
        key = (
            ref.source_type.value,
            ref.source_id,
            ref.page_number,
            ref.char_start,
            ref.char_end,
            ref.row_digest,
        )
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return tuple(out)


def _resolve_evidence(
    evidence_pool: Sequence[EvidenceRef],
    *,
    evidence_idx: int | None = None,
    requested_source_id: str | None = None,
) -> tuple[EvidenceRef, ...]:
    """Bind a fact/claim strictly to real EvidenceRefs via short integer index or source_id."""
    if not evidence_pool:
        return ()

    if evidence_idx is not None and 0 <= evidence_idx < len(evidence_pool):
        return (evidence_pool[evidence_idx],)

    raw_target = (requested_source_id or "").strip()
    if not raw_target:
        return ()

    # Allow 4B models that put "0" or "[0]" inside evidence_source_id
    stripped_idx = raw_target.strip("[]# ")
    if stripped_idx.isdigit():
        idx_val = int(stripped_idx)
        if 0 <= idx_val < len(evidence_pool):
            return (evidence_pool[idx_val],)

    target = raw_target.lower()
    exact = [ref for ref in evidence_pool if ref.source_id.lower() == target]
    if exact:
        return tuple(exact)
    partial = [
        ref
        for ref in evidence_pool
        if target in ref.source_id.lower() or ref.source_id.lower() in target
    ]
    if partial:
        return tuple(partial)

    # Fallback: unambiguous short modality tag ("sql", "document"/"doc", "kg") if only 1 exists
    modality_aliases = {"sql": "sql", "doc": "document", "document": "document", "kg": "kg"}
    if target in modality_aliases:
        matches = [
            ref for ref in evidence_pool if ref.source_type.value == modality_aliases[target]
        ]
        if len(matches) == 1:
            return (matches[0],)
    return ()


def _kg_edge_fallback_evidence(edge_id: str, src: str, rel: str, dst: str) -> EvidenceRef:
    excerpt = f"{src} -[{rel}]-> {dst}"
    digest = sha256(f"kg:{edge_id}:{excerpt}".encode()).hexdigest()
    return EvidenceRef(
        source_type=EvidenceSourceType.KG,
        source_id=f"kg:{edge_id}",
        content_hash=digest,
        excerpt=excerpt,
    )


class InvestigationOrchestrator:
    """Bounded LangGraph neuro-symbolic workflow sharing one ModelProvider (Semaphore(1))."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        tool_registry: ToolRegistry,
        symbolic_engine: SymbolicVerificationEngine | None = None,
        default_max_iterations: int = 4,
    ) -> None:
        self._provider = provider
        self._tools = tool_registry
        self._symbolic = symbolic_engine or SymbolicVerificationEngine()
        self._default_max_iterations = default_max_iterations
        self._compiled = self._build_graph()

    def _build_graph(self) -> Any:
        builder: Any = StateGraph(InvestigationState)
        builder.add_node("plan_and_gather", self._plan_and_gather)
        builder.add_node("symbolic_verify", self._symbolic_verify)
        builder.add_node("synthesize", self._synthesize)

        builder.add_edge(START, "plan_and_gather")
        builder.add_edge("plan_and_gather", "symbolic_verify")
        builder.add_conditional_edges(
            "symbolic_verify",
            self._route_after_verification,
            {
                "plan_and_gather": "plan_and_gather",
                "synthesize": "synthesize",
            },
        )
        builder.add_edge("synthesize", END)
        return builder.compile()

    async def run(
        self,
        question: str,
        *,
        investigation_id: UUID | None = None,
        scope: dict[str, Any] | None = None,
        max_iterations: int | None = None,
    ) -> InvestigationReport:
        """Execute the bounded Detective -> Judge -> Self-Correction -> Synthesis workflow."""
        initial_kwargs: dict[str, Any] = {
            "question": question.strip(),
            "scope": dict(scope or {}),
            "max_iterations": (
                max_iterations if max_iterations is not None else self._default_max_iterations
            ),
        }
        if investigation_id is not None:
            initial_kwargs["investigation_id"] = investigation_id

        initial_state = InvestigationState(**initial_kwargs)
        result_raw = await self._compiled.ainvoke(initial_state)
        final_state = (
            result_raw
            if isinstance(result_raw, InvestigationState)
            else InvestigationState.model_validate(result_raw)
        )
        assert final_state.report is not None
        return final_state.report

    async def _plan_and_gather(self, state: InvestigationState) -> dict[str, Any]:
        """Node 1 (Neural Detective): plan safe tool calls, gather evidence, extract facts."""
        next_iter = state.iteration + 1
        trace = list(state.trace_steps)
        seen_fps = set(state.seen_tool_fingerprints)
        tool_records = list(state.tool_records)
        evidence_pool = list(state.evidence_pool)
        repair_feedback = list(state.repair_feedback)

        sql_schema_tables = state.sql_schema_tables
        sql_schema_catalog = state.sql_schema_catalog
        if not sql_schema_catalog:
            sql_schema_tables = await self._tools.get_sql_schema_tables()
            sql_schema_catalog = await self._tools.get_sql_schema_summary()
        kg_entity_catalog = state.kg_entity_catalog
        if not kg_entity_catalog:
            kg_entity_catalog = await self._tools.get_kg_catalog_summary()

        available_tools = self._tools.available_tool_names()
        succeeded_modalities: set[ToolName] = set(state.succeeded_modalities)
        failed_modalities: set[ToolName] = set(state.failed_modalities)
        untried_tools = [t for t in available_tools if t not in succeeded_modalities]

        tool_catalog = json.dumps(self._tools.describe_tools(), ensure_ascii=False)
        prior_tool_summaries = [
            f"- {rec.tool_name}({json.dumps(rec.args, sort_keys=True)}): {rec.summary}"
            for rec in tool_records[-8:]
        ]
        feedback_block = (
            "\n".join(f"- {hint}" for hint in repair_feedback)
            if repair_feedback
            else "None (initial iteration)."
        )

        # Phase 1A: Plan multi-source tool calls grounded in live SQL & KG catalogs
        plan_messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are the Neural Detective planner for InsightOps AI. Be concise.\n"
                    "Return JSON with three typed lists: `sql_queries`, `document_queries`, "
                    "`kg_queries`:\n"
                    "1. `sql_queries`: Query EACH relevant table SEPARATELY using simple "
                    "`SELECT * FROM <exact_table_name> LIMIT 50` WITHOUT `WHERE` clauses on "
                    "time/period columns so you retrieve ALL periods (current + prior baseline "
                    "for trend & Simpson's Paradox mix-shift checks) and exact values. NEVER "
                    "invent table names and NEVER JOIN tables unless a join key exists in BOTH.\n"
                    "2. `document_queries`: Short 3-10 word keyword queries for policies, decrees, "
                    "contracts, ceilings, or memos.\n"
                    "3. `kg_queries`: Use an EXACT short entity name (2-5 words) from the Live "
                    "KG Entity Catalog below (NOT a sentence).\n"
                    "On iteration 1, populate ALL relevant lists. On iteration > 1, ONLY issue "
                    "the specific missing, failed, or refined tool call(s) requested in Repair "
                    "Feedback and leave already-succeeded lists empty (`[]`). Never repeat prior "
                    "calls.\n"
                    f"Available tools: {tool_catalog}"
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Investigation Question: {state.question}\n"
                    f"Scope: {json.dumps(state.scope, ensure_ascii=False)}\n"
                    f"Iteration: {next_iter}/{state.max_iterations}\n"
                    f"Modalities Without Successful Data Yet: {untried_tools or 'None'}\n"
                    f"Live PostgreSQL Schema Catalog:\n{sql_schema_catalog}\n"
                    f"Live Knowledge Graph Entities: {kg_entity_catalog}\n"
                    f"Prior Tool Calls:\n{chr(10).join(prior_tool_summaries) or 'None'}\n"
                    f"Repair / Tool Error Feedback:\n{feedback_block}\n\n"
                    "Return a concise DetectiveToolPlan JSON."
                ),
            ),
        ]

        plan_resp = await self._provider.generate_structured(
            plan_messages,
            DetectiveToolPlan,
            temperature=0.0,
            max_tokens=1024,
            max_retries=2,
        )
        plan = plan_resp.parsed
        planned_requests = _expand_tool_plan(plan)
        trace.append(
            AuditTraceStep(
                step_index=len(trace),
                iteration=next_iter,
                node="plan_and_gather",
                actor="neural_detective",
                action="plan_tools",
                summary=(
                    f"Planned {len(planned_requests)} tool call(s) "
                    f"(sql={len(plan.sql_queries)}, doc={len(plan.document_queries)}, "
                    f"kg={len(plan.kg_queries)}): {plan.rationale[:240]}"
                ),
                details={
                    "tool_count": len(planned_requests),
                    "sql_count": len(plan.sql_queries),
                    "doc_count": len(plan.document_queries),
                    "kg_count": len(plan.kg_queries),
                    "model": plan_resp.usage.model_name,
                    "latency_ms": plan_resp.usage.latency_ms,
                },
            )
        )

        # Phase 1B: Execute planned tools through fingerprint-guarded ToolRegistry
        new_records: list[ToolExecutionRecord] = []
        rel_by_id: dict[str, RelationalFact] = {f.fact_id: f for f in state.relational_facts}
        temporal_by_id: dict[str, TemporalEvent] = {e.event_id: e for e in state.temporal_events}
        deterministic_mix_segments: dict[str, SegmentPeriodPerformance] = {}
        had_tool_error = False
        needs_baseline_refinement = False

        for rec in planned_requests:
            exec_rec = await self._tools.execute(rec, seen_fingerprints=seen_fps)
            tool_records.append(exec_rec)
            new_records.append(exec_rec)
            evidence_pool.extend(exec_rec.evidence_refs)

            if exec_rec.success and _tool_returned_substantive_data(exec_rec):
                succeeded_modalities.add(exec_rec.tool_name)
            elif exec_rec.success:
                # Tool succeeded technically but returned 0 rows/chunks/nodes -> missing evidence
                failed_modalities.add(exec_rec.tool_name)
                if exec_rec.tool_name == "sql_query":
                    had_tool_error = True
                    zero_hint = (
                        f"[iter {next_iter}] SQL query returned 0 rows "
                        f"({exec_rec.args.get('sql', '')}). Remove WHERE filters and run "
                        "`SELECT * FROM <table_name> LIMIT 50` to inspect all periods and rows."
                    )
                    if zero_hint not in repair_feedback:
                        repair_feedback.append(zero_hint)
                else:
                    empty_hint = (
                        f"[iter {next_iter}] Tool '{exec_rec.tool_name}' returned 0 matches. "
                        "Broaden query keywords/entity names or abstain with "
                        "INSUFFICIENT_EVIDENCE if no source record exists."
                    )
                    if empty_hint not in repair_feedback:
                        repair_feedback.append(empty_hint)
            elif not exec_rec.skipped_duplicate:
                had_tool_error = True
                failed_modalities.add(exec_rec.tool_name)
                err_hint = (
                    f"[iter {next_iter}] Tool '{exec_rec.tool_name}' failed: "
                    f"{exec_rec.error or exec_rec.summary}. Fix arguments using the Live "
                    "PostgreSQL Schema Catalog or concrete entity names and retry."
                )
                if err_hint not in repair_feedback:
                    repair_feedback.append(err_hint)

            # Auto-project KG edges returned by kg_traverse into grounded RelationalFacts
            if exec_rec.success and exec_rec.tool_name == "kg_traverse":
                kg_ev = exec_rec.evidence_refs
                for edge in exec_rec.payload.get("edges", []):
                    edge_id = str(edge.get("edge_id", ""))
                    src_label = str(edge.get("source_label", ""))
                    dst_label = str(edge.get("target_label", ""))
                    rel_type = str(edge.get("relation_type", ""))
                    if edge_id and src_label and dst_label and rel_type:
                        fid = f"kg_edge:{edge_id}"
                        ev_tuple = (
                            kg_ev
                            if kg_ev
                            else (
                                _kg_edge_fallback_evidence(edge_id, src_label, rel_type, dst_label),
                            )
                        )
                        rel_by_id[fid] = RelationalFact(
                            fact_id=fid,
                            predicate=rel_type,
                            subject=src_label,
                            target=dst_label,
                            evidence=ev_tuple,
                        )

            trace.append(
                AuditTraceStep(
                    step_index=len(trace),
                    iteration=next_iter,
                    node="plan_and_gather",
                    actor=f"tool:{exec_rec.tool_name}",
                    action=(
                        "tool_skipped_duplicate" if exec_rec.skipped_duplicate else "tool_executed"
                    ),
                    summary=exec_rec.summary,
                    details={
                        "fingerprint": exec_rec.fingerprint[:16],
                        "success": exec_rec.success,
                        "skipped_duplicate": exec_rec.skipped_duplicate,
                        "evidence_count": len(exec_rec.evidence_refs),
                        "error": exec_rec.error,
                    },
                )
            )

        # Deterministically derive authoritative two-period (segment, period, num <= den) segments
        # and timestamped TemporalEvents across all successful SQL tool records.
        for sql_rec in tool_records:
            if not (sql_rec.success and sql_rec.tool_name == "sql_query"):
                continue
            sql_rows = sql_rec.payload.get("rows", [])
            if isinstance(sql_rows, list) and sql_rows and sql_rec.evidence_refs:
                for seg in infer_mix_shift_segments_from_rows(
                    sql_rows,
                    evidence=sql_rec.evidence_refs,
                ):
                    deterministic_mix_segments.setdefault(seg.segment, seg)
                for tev in infer_temporal_events_from_rows(
                    sql_rows,
                    evidence=sql_rec.evidence_refs,
                ):
                    temporal_by_id.setdefault(tev.event_id, tev)

        if len(deterministic_mix_segments) < 2:
            for sql_rec in new_records:
                if not (sql_rec.success and sql_rec.tool_name == "sql_query"):
                    continue
                sql_rows = sql_rec.payload.get("rows", [])
                if not (isinstance(sql_rows, list) and sql_rows):
                    continue
                norm_sql = str(
                    sql_rec.payload.get("normalized_sql") or sql_rec.args.get("sql") or ""
                )
                period_gap = find_single_period_filter_gap(
                    norm_sql,
                    sql_rows,
                    sql_schema_tables,
                )
                if period_gap is not None:
                    needs_baseline_refinement = True
                    gap_hint = f"[iter {next_iter}] {period_gap}"
                    if gap_hint not in repair_feedback:
                        repair_feedback.append(gap_hint)

        deduped_pool = _dedup_evidence(evidence_pool)
        ref_key_to_idx: dict[
            tuple[str, str, int | None, int | None, int | None, str | None], int
        ] = {
            (
                ref.source_type.value,
                ref.source_id,
                ref.page_number,
                ref.char_start,
                ref.char_end,
                ref.row_digest,
            ): idx
            for idx, ref in enumerate(deduped_pool)
        }

        def _record_evidence_indices(rec: ToolExecutionRecord) -> list[int]:
            idxs: list[int] = []
            for ref in rec.evidence_refs:
                key = (
                    ref.source_type.value,
                    ref.source_id,
                    ref.page_number,
                    ref.char_start,
                    ref.char_end,
                    ref.row_digest,
                )
                idx_val = ref_key_to_idx.get(key)
                if idx_val is not None and idx_val not in idxs:
                    idxs.append(idx_val)
            return idxs

        # Phase 1C: Extract structured facts, policy rules, mix-shift segments, and claims
        evidence_catalog = [
            {
                "evidence_idx": idx,
                "source_id": ref.source_id,
                "source_type": ref.source_type.value,
                "page_number": ref.page_number,
                "excerpt": (ref.excerpt or "")[:400],
            }
            for idx, ref in enumerate(deduped_pool)
        ]
        tool_output_digest = [
            {
                "tool": rec.tool_name,
                "success": rec.success,
                "evidence_indices": _record_evidence_indices(rec),
                "summary": rec.summary,
                "rows": rec.payload.get("rows", [])[:15] if rec.tool_name == "sql_query" else None,
                "hits": [
                    {
                        "source_id": h.get("evidence_ref", {}).get("source_id"),
                        "page": h.get("evidence_ref", {}).get("page_number"),
                        "text": str(h.get("text", ""))[:350],
                    }
                    for h in rec.payload.get("hits", [])[:5]
                ]
                if rec.tool_name == "document_search"
                else None,
                "kg_edges": rec.payload.get("edges", [])[:15]
                if rec.tool_name == "kg_traverse"
                else None,
                "kg_conflicts": rec.payload.get("derived_conflicts", [])
                if rec.tool_name == "kg_traverse"
                else None,
            }
            for rec in tool_records
            if rec.success
        ]

        updated_feedback_block = (
            "\n".join(f"- {hint}" for hint in repair_feedback)
            if repair_feedback
            else "None (initial iteration)."
        )
        extract_messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are the Neural Analyst extracting concise structured facts for a "
                    "deterministic Symbolic Judge strictly from gathered tool outputs:\n"
                    "- Rule A (SQL-Column Metric & Row-Entity Fidelity): Set `NumericFact.entity` "
                    "to the exact primary entity column value FROM THAT SPECIFIC SQL ROW (NEVER "
                    "attach a regional row's counts to an unrelated dossier/record ID). Use the "
                    "EXACT SQL column name as `metric`. Emit realized/observed measurements in "
                    "`numeric_facts` ONLY — NEVER emit a document policy cap/ceiling/limit as a "
                    "`NumericFact` (put ceilings ONLY in `policy_rules`).\n"
                    "- Rule B (Numeric Policy Rules): Whenever ANY document states a maximum cap, "
                    "ceiling, floor, or threshold (e.g. 'plafonne a X', 'capped at X', 'max X', "
                    "'at least X'), ALWAYS emit a PolicyRule (`operator`: `<=` or `>=`, "
                    "`threshold`: X) whose `metric` is THAT EXACT SAME SQL column name, with "
                    "matching `entity_scope` and `period_scope`. NEVER put text strings in "
                    "`policy_rules`.\n"
                    "- Rule C (Categorical & Causal Relations): Put functional categorical "
                    "attributes (e.g. `CONTRACT_TYPE`, `STATUS`, `ELIGIBILITY`) in "
                    "`relational_facts` using UPPERCASE `predicate`, the SAME `subject` ID across "
                    "SQL and Document, and the exact categorical value in `target` (emit one entry "
                    "per source). Whenever a document/memo alleges that event X caused or "
                    "triggered event Y, emit a `RelationalFact` with `predicate='CAUSES'`, "
                    "`subject=<exact cause event_id or label>`, `target=<exact effect event_id "
                    "or label>`, and emit any document-only dated events in `temporal_events`.\n"
                    "- Rule D (Regional/Segment Rate Tables): Multi-row segment/region numerator "
                    "& denominator rate tables are ingested automatically by the deterministic "
                    "symbolic mix-shift engine — DO NOT emit regional numerator/denominator counts "
                    "in `numeric_facts` or `relational_facts`.\n"
                    "- Rule E (Evidence Binding & Claims): Set integer `evidence_idx` (0, 1, 2...) "
                    "on EVERY item, and emit 2-3 grounded `claims` with non-empty "
                    "`evidence_indices` covering SQL, document, and KG findings."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Question: {state.question}\n"
                    f"Iteration: {next_iter}/{state.max_iterations}\n"
                    f"Retrieved Evidence Catalog (reference by integer evidence_idx):\n"
                    f"{json.dumps(evidence_catalog, ensure_ascii=False)}\n"
                    f"Tool Outputs:\n"
                    f"{json.dumps(tool_output_digest, ensure_ascii=False)}\n"
                    f"Symbolic Judge Repair Feedback:\n{updated_feedback_block}\n\n"
                    "Return a DetectiveExtraction JSON."
                ),
            ),
        ]

        extract_resp = await self._provider.generate_structured(
            extract_messages,
            DetectiveExtraction,
            temperature=0.0,
            max_tokens=1600,
            max_retries=2,
        )
        extracted = extract_resp.parsed

        # Merge / revise numeric facts, policy rules, relational facts, and mix-shift segments.
        # Deduplicate semantically identical facts/rules from the same source across iterations
        # while allowing same fact_id revisions to overwrite stale values cleanly.
        numeric_by_id: dict[str, NumericFact] = {f.fact_id: f for f in state.numeric_facts}
        seen_numeric_sigs: dict[tuple[str, str, str, float, str], str] = {
            (
                f.entity.strip().lower(),
                f.metric.strip().lower(),
                f.period.strip().lower(),
                round(f.value, 6),
                f.evidence[0].source_type.value if f.evidence else "",
            ): f.fact_id
            for f in state.numeric_facts
        }
        for p_nf in extracted.numeric_facts:
            ev = _resolve_evidence(deduped_pool, evidence_idx=p_nf.evidence_idx)
            if not ev:
                continue
            sig = (
                p_nf.entity.strip().lower(),
                p_nf.metric.strip().lower(),
                p_nf.period.strip().lower(),
                round(p_nf.value, 6),
                ev[0].source_type.value,
            )
            existing_id = seen_numeric_sigs.get(sig)
            if existing_id is not None and existing_id != p_nf.fact_id:
                continue
            numeric_by_id[p_nf.fact_id] = NumericFact(
                fact_id=p_nf.fact_id,
                metric=p_nf.metric,
                value=p_nf.value,
                entity=p_nf.entity,
                period=p_nf.period,
                unit=p_nf.unit,
                evidence=ev,
            )
            seen_numeric_sigs[sig] = p_nf.fact_id

        policy_by_id: dict[str, PolicyRule] = {r.rule_id: r for r in state.policy_rules}
        seen_policy_sigs: dict[tuple[str, str, float, str, str], str] = {
            (
                r.metric.strip().lower(),
                r.operator.value,
                round(r.threshold, 6),
                (r.entity_scope or "").strip().lower(),
                (r.period_scope or "").strip().lower(),
            ): r.rule_id
            for r in state.policy_rules
        }
        for p_pr in extracted.policy_rules:
            ev = _resolve_evidence(deduped_pool, evidence_idx=p_pr.evidence_idx)
            if not ev:
                continue
            psig = (
                p_pr.metric.strip().lower(),
                p_pr.operator.value,
                round(p_pr.threshold, 6),
                (p_pr.entity_scope or "").strip().lower(),
                (p_pr.period_scope or "").strip().lower(),
            )
            existing_rule_id = seen_policy_sigs.get(psig)
            if existing_rule_id is not None and existing_rule_id != p_pr.rule_id:
                continue
            policy_by_id[p_pr.rule_id] = PolicyRule(
                rule_id=p_pr.rule_id,
                name=p_pr.name,
                metric=p_pr.metric,
                operator=p_pr.operator,
                threshold=p_pr.threshold,
                entity_scope=p_pr.entity_scope,
                period_scope=p_pr.period_scope,
                evidence=ev,
            )
            seen_policy_sigs[psig] = p_pr.rule_id

        for p_te in extracted.temporal_events:
            ev = _resolve_evidence(deduped_pool, evidence_idx=p_te.evidence_idx)
            if ev and p_te.event_id not in temporal_by_id:
                occurred_at = (
                    p_te.occurred_at
                    if p_te.occurred_at.tzinfo is not None
                    else p_te.occurred_at.replace(tzinfo=UTC)
                )
                temporal_by_id[p_te.event_id] = TemporalEvent(
                    event_id=p_te.event_id,
                    label=p_te.label,
                    entity=p_te.entity,
                    occurred_at=occurred_at,
                    evidence=ev,
                )

        for p_rf in extracted.relational_facts:
            ev = _resolve_evidence(deduped_pool, evidence_idx=p_rf.evidence_idx)
            if ev:
                rel_by_id[p_rf.fact_id] = RelationalFact(
                    fact_id=p_rf.fact_id,
                    predicate=p_rf.predicate,
                    subject=p_rf.subject,
                    target=p_rf.target,
                    evidence=ev,
                )

        # Authoritative SQL-derived mix-shift segments take precedence over LLM guesses
        if len(deterministic_mix_segments) >= 2:
            mix_segments_by_name = dict(deterministic_mix_segments)
        elif needs_baseline_refinement:
            mix_segments_by_name = {}
        else:
            mix_segments_by_name = {s.segment: s for s in state.mix_shift_segments}
            for p_seg in extracted.mix_shift_segments:
                ev = _resolve_evidence(deduped_pool, evidence_idx=p_seg.evidence_idx)
                if ev:
                    mix_segments_by_name[p_seg.segment] = SegmentPeriodPerformance(
                        segment=p_seg.segment,
                        p1_numerator=p_seg.p1_numerator,
                        p1_denominator=p_seg.p1_denominator,
                        p2_numerator=p_seg.p2_numerator,
                        p2_denominator=p_seg.p2_denominator,
                        evidence=ev,
                    )

        # Build candidate Claims and Hypothesis for the current iteration
        candidate_claims: list[Claim] = []
        for p_claim in extracted.claims:
            resolved_refs: list[EvidenceRef] = []
            for e_idx in p_claim.evidence_indices:
                resolved_refs.extend(_resolve_evidence(deduped_pool, evidence_idx=e_idx))
            dedup_claim_ev = _dedup_evidence(resolved_refs)
            claim_status = (
                EpistemicStatus.VERIFIED
                if dedup_claim_ev
                else EpistemicStatus.INSUFFICIENT_EVIDENCE
            )
            candidate_claims.append(
                Claim(
                    statement=p_claim.statement,
                    status=claim_status,
                    confidence=p_claim.confidence if dedup_claim_ev else 0.0,
                    evidence=dedup_claim_ev,
                )
            )

        candidate_hypotheses: list[Hypothesis] = []
        if extracted.hypothesis_title.strip():
            has_verified_support = any(
                c.status == EpistemicStatus.VERIFIED for c in candidate_claims
            )
            candidate_hypotheses.append(
                Hypothesis(
                    title=extracted.hypothesis_title.strip(),
                    description=(
                        extracted.hypothesis_description.strip()
                        or extracted.hypothesis_title.strip()
                    ),
                    status=(
                        EpistemicStatus.VERIFIED
                        if has_verified_support
                        else EpistemicStatus.INSUFFICIENT_EVIDENCE
                    ),
                    supporting_claims=tuple(candidate_claims),
                )
            )

        trace.append(
            AuditTraceStep(
                step_index=len(trace),
                iteration=next_iter,
                node="plan_and_gather",
                actor="neural_analyst",
                action="extract_facts_and_claims",
                summary=(
                    f"Extracted {len(numeric_by_id)} numeric fact(s), "
                    f"{len(policy_by_id)} policy rule(s), {len(rel_by_id)} relational fact(s), "
                    f"{len(mix_segments_by_name)} mix-shift segment(s), "
                    f"{len(candidate_claims)} claim(s)."
                ),
                details={
                    "numeric_facts": len(numeric_by_id),
                    "policy_rules": len(policy_by_id),
                    "relational_facts": len(rel_by_id),
                    "claims": len(candidate_claims),
                    "model": extract_resp.usage.model_name,
                },
            )
        )

        return {
            "iteration": next_iter,
            "sql_schema_catalog": sql_schema_catalog,
            "sql_schema_tables": sql_schema_tables,
            "kg_entity_catalog": kg_entity_catalog,
            "last_iteration_had_tool_error": had_tool_error,
            "needs_baseline_refinement": needs_baseline_refinement
            and len(mix_segments_by_name) < 2,
            "failed_modalities": tuple(sorted(failed_modalities)),
            "succeeded_modalities": tuple(sorted(succeeded_modalities)),
            "seen_tool_fingerprints": tuple(sorted(seen_fps)),
            "tool_records": tuple(tool_records),
            "evidence_pool": deduped_pool,
            "numeric_facts": tuple(numeric_by_id.values()),
            "temporal_events": tuple(temporal_by_id.values()),
            "relational_facts": tuple(rel_by_id.values()),
            "policy_rules": tuple(policy_by_id.values()),
            "mix_shift_segments": tuple(mix_segments_by_name.values()),
            "claims": tuple(candidate_claims),
            "hypotheses": tuple(candidate_hypotheses),
            "repair_feedback": tuple(repair_feedback),
            "trace_steps": tuple(trace),
        }

    def _symbolic_verify(self, state: InvestigationState) -> dict[str, Any]:
        """Node 2 (Deterministic Judge): run all 4 symbolic layers with ZERO LLM calls."""
        fact_store = state.build_fact_store()
        mix_analyses = (
            [("Regional Performance Mix-Shift", state.mix_shift_segments)]
            if state.mix_shift_segments
            else []
        )
        rules = (
            (*DEFAULT_CONFLICT_OF_INTEREST_RULES, *DEFAULT_SUPPLY_CHAIN_RULES)
            if state.relational_facts
            else ()
        )

        verification = self._symbolic.verify(
            fact_store,
            claims=state.claims,
            hypotheses=state.hypotheses,
            mix_shift_analyses=mix_analyses,
            datalog_rules=rules,
            flag_predicates=("CONFLICT_OF_INTEREST", "SUPPLY_CHAIN_RISK"),
            run_smt_fact_store_check=bool(state.numeric_facts or state.policy_rules),
        )

        # Epistemic Coverage Gate: partial tool failure can NEVER certify VERIFIED
        unresolved_failed = sorted(set(state.failed_modalities) - set(state.succeeded_modalities))
        if unresolved_failed:
            gate_msg = (
                "Epistemic Coverage Gate: planned tool modality/modalities "
                f"{unresolved_failed} failed and never succeeded; refusing to certify "
                "VERIFIED on partial evidence."
            )
            gate_hint = (
                f"Retry failed tool modality/modalities {unresolved_failed} with valid "
                "parameters before finalizing the verdict."
            )
            gate_ce = CounterexampleWitness(
                layer=VerificationLayer.EPISTEMIC,
                rule_name="epistemic_tool_coverage_gate",
                explanation=gate_msg,
                conflicting_ids=tuple(unresolved_failed),
                expected={"all_planned_modalities_succeeded": True},
                observed={
                    "unresolved_failed_modalities": unresolved_failed,
                    "succeeded_modalities": list(state.succeeded_modalities),
                },
                repair_hint=gate_hint,
            )
            gate_finding = VerificationFinding(
                layer=VerificationLayer.EPISTEMIC,
                rule_name="epistemic_tool_coverage_gate",
                passed=False,
                severity=VerificationSeverity.VIOLATION,
                summary=gate_msg,
                details=gate_ce.observed,
                counterexample=gate_ce,
                repair_hint=gate_hint,
            )
            downgraded_status = (
                EpistemicStatus.INSUFFICIENT_EVIDENCE
                if verification.overall_status == EpistemicStatus.VERIFIED
                else verification.overall_status
            )
            verification = verification.model_copy(
                update={
                    "overall_status": downgraded_status,
                    "violations": (*verification.violations, gate_finding),
                    "counterexamples": (*verification.counterexamples, gate_ce),
                    "repair_hints": (*verification.repair_hints, gate_hint),
                }
            )

        feedback = list(state.repair_feedback)
        for hint in verification.repair_hints:
            tagged = f"[iter {state.iteration}] {hint}"
            if tagged not in feedback:
                feedback.append(tagged)

        trace = list(state.trace_steps)
        trace.append(
            AuditTraceStep(
                step_index=len(trace),
                iteration=state.iteration,
                node="symbolic_verify",
                actor="symbolic_judge",
                action="verify_fact_store",
                summary=(
                    f"Symbolic Judge verdict={verification.overall_status.value}: "
                    f"{len(verification.passed_checks)} passed, "
                    f"{len(verification.violations)} violation(s), "
                    f"{len(verification.warnings)} warning(s), "
                    f"{len(verification.contradictions)} contradiction(s)."
                ),
                details={
                    "overall_status": verification.overall_status.value,
                    "passed_count": len(verification.passed_checks),
                    "violation_count": len(verification.violations),
                    "warning_count": len(verification.warnings),
                    "contradiction_count": len(verification.contradictions),
                    "counterexample_count": len(verification.counterexamples),
                },
            )
        )

        return {
            "latest_verification": verification,
            "repair_feedback": tuple(feedback),
            "trace_steps": tuple(trace),
        }

    def _route_after_verification(
        self,
        state: InvestigationState,
    ) -> Literal["plan_and_gather", "synthesize"]:
        """Deterministic conditional router governing bounded self-correction vs termination."""
        verification = state.latest_verification
        if verification is None:
            return "synthesize"

        if state.iteration >= state.max_iterations:
            return "synthesize"

        unresolved_failed = set(state.failed_modalities) - set(state.succeeded_modalities)
        if (
            state.last_iteration_had_tool_error
            or unresolved_failed
            or state.needs_baseline_refinement
        ):
            return "plan_and_gather"

        if verification.overall_status == EpistemicStatus.VERIFIED:
            return "synthesize"

        available_tools = set(self._tools.available_tool_names())
        succeeded_tools = set(state.succeeded_modalities)
        has_untried_modalities = bool(available_tools - succeeded_tools)

        # Grounded cross-source CONTRADICTED with all modalities gathered is a final finding
        if verification.overall_status == EpistemicStatus.CONTRADICTED:
            if has_untried_modalities:
                return "plan_and_gather"
            return "synthesize"

        if verification.overall_status == EpistemicStatus.REFUTED:
            non_gate_violations = [
                v for v in verification.violations if v.rule_name != "epistemic_tool_coverage_gate"
            ]
            has_grounded_refutation = any(
                _is_grounded_world_refutation(v) for v in non_gate_violations
            )
            has_recoverable_error = any(
                not _is_grounded_world_refutation(v) and v.layer != VerificationLayer.SMT
                for v in non_gate_violations
            )
            if has_grounded_refutation and not has_recoverable_error and not has_untried_modalities:
                return "synthesize"
            return "plan_and_gather"

        # INSUFFICIENT_EVIDENCE with remaining budget: retry if any configured tool modality
        # has not yet produced successful data, OR if grounded evidence exists and only a
        # recoverable missing-citation claim/hypothesis error prevented certification.
        has_recoverable_grounding_gap = bool(state.evidence_pool) and any(
            v.rule_name in {"epistemic_ungrounded_claim", "epistemic_ungrounded_hypothesis"}
            for v in verification.violations
        )
        if has_untried_modalities or has_recoverable_grounding_gap:
            return "plan_and_gather"

        return "synthesize"

    async def _synthesize(self, state: InvestigationState) -> dict[str, Any]:
        """Node 3 (Synthesis): emit auditable InvestigationReport honoring Symbolic Judge."""
        verification = state.latest_verification
        final_verdict = self._determine_final_verdict(state)

        summary_context = {
            "question": state.question,
            "final_verdict": final_verdict.value,
            "iterations_used": state.iteration,
            "claims": [c.statement for c in state.claims],
            "passed_checks": (
                [f.summary for f in verification.passed_checks] if verification else []
            ),
            "violations": ([f.summary for f in verification.violations] if verification else []),
            "warnings": ([f.summary for f in verification.warnings] if verification else []),
            "contradictions": (
                [w.explanation for w in verification.contradictions] if verification else []
            ),
        }

        try:
            synth_resp = await self._provider.generate_structured(
                [
                    LLMMessage(
                        role="system",
                        content=(
                            "You are the Synthesis Officer for InsightOps AI. Summarize ONLY "
                            "the symbolically verified facts, detected violations, warnings, and "
                            "contradictions. Never contradict the deterministic final_verdict or "
                            "invent citations."
                        ),
                    ),
                    LLMMessage(
                        role="user",
                        content=json.dumps(summary_context, ensure_ascii=False),
                    ),
                ],
                SynthesisNarrative,
                temperature=0.0,
                max_tokens=768,
                max_retries=1,
            )
            executive_summary = synth_resp.parsed.executive_summary
            key_findings = tuple(synth_resp.parsed.key_findings)
        except Exception as exc:
            logger.warning("synthesis_llm_fallback", error=str(exc))
            executive_summary = self._fallback_summary(state, final_verdict)
            key_findings = (
                *(f.summary for f in (verification.violations if verification else ())),
                *(f.summary for f in (verification.warnings if verification else ())),
                *(f.summary for f in (verification.passed_checks[:5] if verification else ())),
            )

        trace = list(state.trace_steps)
        trace.append(
            AuditTraceStep(
                step_index=len(trace),
                iteration=state.iteration,
                node="synthesize",
                actor="synthesis_officer",
                action="emit_investigation_report",
                summary=f"Completed investigation with verdict={final_verdict.value}.",
                details={
                    "final_verdict": final_verdict.value,
                    "iterations_used": state.iteration,
                    "evidence_count": len(state.evidence_pool),
                },
            )
        )

        # Downgrade candidate claim statuses if final_verdict is not VERIFIED
        adjudicated_claims: list[Claim] = []
        for claim in state.claims:
            if len(claim.evidence) == 0:
                adjudicated_claims.append(
                    claim.model_copy(
                        update={"status": EpistemicStatus.INSUFFICIENT_EVIDENCE, "confidence": 0.0}
                    )
                )
            elif final_verdict == EpistemicStatus.VERIFIED:
                adjudicated_claims.append(claim)
            else:
                adjudicated_claims.append(claim.model_copy(update={"status": final_verdict}))

        report = InvestigationReport(
            investigation_id=state.investigation_id,
            question=state.question,
            status="completed",
            final_verdict=final_verdict,
            executive_summary=executive_summary,
            key_findings=key_findings,
            iterations_used=state.iteration,
            max_iterations=state.max_iterations,
            claims=tuple(adjudicated_claims),
            hypotheses=state.hypotheses,
            verification_report=verification,
            contradictions=(verification.contradictions if verification else ()),
            counterexamples=(verification.counterexamples if verification else ()),
            evidence_refs=_dedup_evidence(state.evidence_pool),
            repair_feedback=state.repair_feedback,
            trace_steps=tuple(trace),
            created_at=state.created_at,
            completed_at=datetime.now(UTC),
        )

        return {
            "final_verdict": final_verdict,
            "trace_steps": tuple(trace),
            "report": report,
        }

    @staticmethod
    def _determine_final_verdict(state: InvestigationState) -> EpistemicStatus:
        verification = state.latest_verification
        if verification is None:
            return EpistemicStatus.INSUFFICIENT_EVIDENCE
        unresolved_failed = set(state.failed_modalities) - set(state.succeeded_modalities)
        if verification.contradictions:
            return EpistemicStatus.CONTRADICTED
        has_grounded_refutation = any(
            _is_grounded_world_refutation(v) for v in verification.violations
        )
        if verification.overall_status == EpistemicStatus.REFUTED and has_grounded_refutation:
            return EpistemicStatus.REFUTED
        if unresolved_failed:
            return EpistemicStatus.INSUFFICIENT_EVIDENCE
        if verification.overall_status == EpistemicStatus.VERIFIED:
            return EpistemicStatus.VERIFIED
        # Budget exhausted or no grounded facts -> never fabricate VERIFIED
        if state.iteration >= state.max_iterations or not (
            state.numeric_facts
            or state.temporal_events
            or state.relational_facts
            or state.policy_rules
        ):
            return EpistemicStatus.INSUFFICIENT_EVIDENCE
        return verification.overall_status

    @staticmethod
    def _fallback_summary(state: InvestigationState, verdict: EpistemicStatus) -> str:
        verification = state.latest_verification
        v_count = len(verification.violations) if verification else 0
        c_count = len(verification.contradictions) if verification else 0
        w_count = len(verification.warnings) if verification else 0
        return (
            f"Investigation '{state.question}' concluded with verdict {verdict.value} "
            f"after {state.iteration}/{state.max_iterations} iteration(s): "
            f"{v_count} symbolic violation(s), {c_count} cross-source contradiction(s), "
            f"and {w_count} warning(s)."
        )
