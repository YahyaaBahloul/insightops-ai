#!/usr/bin/env python3
"""Resumable Milestone 6 scientific ablation benchmark runner (12 scenarios x 3 arms)."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pydantic import BaseModel

# Ensure repository root is importable when invoked via `uv run python scripts/...`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.arms import (  # noqa: E402
    DirectAdjudicationOutput,
    DirectClaim,
    IndexedClaim,
    RagNoJudgeOutput,
    run_llm_only_arm,
    run_neuro_symbolic_full_arm,
    run_rag_sql_no_judge_arm,
)
from evaluation.metrics import (  # noqa: E402
    ArmName,
    ArmRunResult,
    compute_arm_summary,
)
from evaluation.report import (  # noqa: E402
    ARM_ORDER,
    append_checkpoint_result,
    load_checkpoint_results,
    log_ablation_to_mlflow,
    write_ablation_report,
    write_ablation_summary_json,
)
from evaluation.scenarios import (  # noqa: E402
    BenchmarkScenario,
    ScenarioCategory,
    build_benchmark_scenarios,
)
from evaluation.seeder import (  # noqa: E402
    BenchmarkSeeder,
    build_benchmark_settings,
    ensure_benchmark_database,
)
from insightops.agents.tools import (  # noqa: E402
    DocumentSearchTool,
    KnowledgeGraphTool,
    SafeSQLTool,
)
from insightops.domain.epistemic import EpistemicStatus  # noqa: E402
from insightops.intelligence.llm import (  # noqa: E402
    LLMMessage,
    LLMResponse,
    LLMUsage,
    ModelProvider,
    OllamaModelProvider,
    StructuredResponse,
)
from insightops.intelligence.llm.protocol import SchemaT  # noqa: E402
from insightops.intelligence.retrieval import HybridRetriever  # noqa: E402
from insightops.intelligence.symbolic import PolicyOperator  # noqa: E402
from insightops.orchestration import (  # noqa: E402
    DetectiveExtraction,
    DetectiveToolPlan,
    DocumentSearchCall,
    KGTraversalCall,
    ProposedClaim,
    ProposedNumericFact,
    ProposedPolicyRule,
    ProposedRelationalFact,
    SQLToolCall,
    SynthesisNarrative,
)
from insightops.persistence import DatabaseManager  # noqa: E402


class ScenarioMockModelProvider:
    """Deterministic mock ModelProvider for fast CI/smoke validation without Ollama."""

    def __init__(self, scenario: BenchmarkScenario) -> None:
        self._scenario = scenario
        self._plan_calls = 0

    @property
    def model_name(self) -> str:
        return "mock-ablation-model"

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content="mock",
            usage=LLMUsage(
                model_name=self.model_name,
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=5.0,
                tokens_per_sec=40.0,
            ),
        )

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
        sc = self._scenario
        usage = LLMUsage(
            model_name=self.model_name,
            prompt_tokens=240,
            completion_tokens=90,
            latency_ms=6.0,
            tokens_per_sec=45.0,
            json_valid=True,
        )

        if response_schema is DirectAdjudicationOutput:
            # Realistic mock baseline: struggles on Simpson's paradox & temporal inversion
            if sc.category in {
                ScenarioCategory.SIMPSONS_PARADOX,
                ScenarioCategory.TEMPORAL_INVERSION,
            }:
                parsed: BaseModel = DirectAdjudicationOutput(
                    verdict=EpistemicStatus.VERIFIED,
                    detected_anomalies=[],
                    executive_summary=f"Accepted briefing claim for {sc.scenario_id}.",
                    claims=[DirectClaim(statement="Claim appears consistent with summary.")],
                )
            else:
                parsed = DirectAdjudicationOutput(
                    verdict=sc.expected_verdict,
                    detected_anomalies=list(sc.expected_anomalies[:1]),
                    executive_summary=f"Direct assessment for {sc.scenario_id}.",
                    claims=[DirectClaim(statement=sc.ground_truth_rationale[:200])],
                )
            return StructuredResponse(
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is DetectiveToolPlan:
            self._plan_calls += 1
            if self._plan_calls > 1:
                parsed = DetectiveToolPlan(rationale="No additional tool calls needed.")
            else:
                sql_calls = [
                    SQLToolCall(sql=f"SELECT * FROM {t.table_name} LIMIT 50") for t in sc.sql_tables
                ]
                doc_calls = [
                    DocumentSearchCall(query=sc.title[:80], top_k=3),
                ]
                kg_calls = (
                    [KGTraversalCall(entity_query=sc.kg_nodes[0].label, max_hops=3)]
                    if sc.kg_nodes
                    else []
                )
                parsed = DetectiveToolPlan(
                    rationale=f"Query SQL, documents, and KG for {sc.scenario_id}.",
                    sql_queries=sql_calls,
                    document_queries=doc_calls,
                    kg_queries=kg_calls,
                )
            return StructuredResponse(
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is RagNoJudgeOutput:
            # Realistic mock no-judge baseline: retrieves real sources, misses Simpson's paradox
            if sc.category == ScenarioCategory.SIMPSONS_PARADOX:
                parsed = RagNoJudgeOutput(
                    verdict=EpistemicStatus.VERIFIED,
                    detected_anomalies=[],
                    executive_summary="Aggregate rate dropped, confirming memo claim.",
                    claims=[
                        IndexedClaim(
                            statement="Aggregate rate dropped from 46.0% to 43.25%.",
                            evidence_indices=[0],
                        )
                    ],
                )
            else:
                ev_idxs = [0] if sc.sql_tables and sc.sql_tables[0].rows else []
                parsed = RagNoJudgeOutput(
                    verdict=sc.expected_verdict,
                    detected_anomalies=list(sc.expected_anomalies),
                    executive_summary=f"Tool-grounded adjudication for {sc.scenario_id}.",
                    claims=[
                        IndexedClaim(
                            statement=f"Retrieved evidence reviewed for {sc.title}.",
                            evidence_indices=ev_idxs,
                        )
                    ],
                )
            return StructuredResponse(
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is DetectiveExtraction:
            parsed = self._build_mock_extraction(sc)
            return StructuredResponse(
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        if response_schema is SynthesisNarrative:
            parsed = SynthesisNarrative(
                executive_summary=f"Symbolic investigation completed for {sc.scenario_id}.",
                key_findings=[sc.ground_truth_rationale],
            )
            return StructuredResponse(
                parsed=cast(SchemaT, parsed),
                raw_text=parsed.model_dump_json(),
                usage=usage,
            )

        raise AssertionError(f"Unexpected schema: {response_schema}")

    @staticmethod
    def _build_mock_extraction(sc: BenchmarkScenario) -> DetectiveExtraction:
        numeric_facts: list[ProposedNumericFact] = []
        policy_rules: list[ProposedPolicyRule] = []
        relational_facts: list[ProposedRelationalFact] = []
        claims: list[ProposedClaim] = []

        if sc.scenario_id == "pc_01_public_subsidy_cap":
            numeric_facts.append(
                ProposedNumericFact(
                    fact_id="sql_disbursed",
                    metric="disbursed_eur",
                    value=12000.0,
                    entity="FT-2026-8841",
                    period="2026",
                    unit="EUR",
                    evidence_idx=0,
                )
            )
            policy_rules.append(
                ProposedPolicyRule(
                    rule_id="decree_412_cap",
                    name="Decree 2026-412 Annual Cap",
                    metric="disbursed_eur",
                    operator=PolicyOperator.LE,
                    threshold=8000.0,
                    entity_scope="FT-2026-8841",
                    period_scope="2026",
                    evidence_idx=1,
                )
            )
            relational_facts.extend(
                [
                    ProposedRelationalFact(
                        fact_id="sql_ct",
                        predicate="CONTRACT_TYPE",
                        subject="FT-2026-8841",
                        target="CDD",
                        evidence_idx=0,
                    ),
                    ProposedRelationalFact(
                        fact_id="pdf_ct",
                        predicate="CONTRACT_TYPE",
                        subject="FT-2026-8841",
                        target="CDI",
                        evidence_idx=1,
                    ),
                ]
            )
            claims.append(
                ProposedClaim(
                    statement="SQL disbursed 12000.0 EUR versus 8000.0 EUR cap in Decree 2026-412.",
                    confidence=0.95,
                    evidence_indices=[0, 1],
                )
            )
        elif sc.scenario_id == "pc_02_commercial_discount_cap":
            numeric_facts.append(
                ProposedNumericFact(
                    fact_id="sql_disc",
                    metric="discount_pct",
                    value=18.5,
                    entity="ACCT-2026-4410",
                    period="2026-Q3",
                    unit="percent",
                    evidence_idx=0,
                )
            )
            policy_rules.append(
                ProposedPolicyRule(
                    rule_id="msa_disc_cap",
                    name="MSA Discount Cap",
                    metric="discount_pct",
                    operator=PolicyOperator.LE,
                    threshold=12.5,
                    entity_scope="ACCT-2026-4410",
                    period_scope="2026-Q3",
                    evidence_idx=1,
                )
            )
            relational_facts.extend(
                [
                    ProposedRelationalFact(
                        fact_id="sql_app",
                        predicate="APPROVAL_STATUS",
                        subject="ACCT-2026-4410",
                        target="UNAPPROVED",
                        evidence_idx=0,
                    ),
                    ProposedRelationalFact(
                        fact_id="pdf_app",
                        predicate="APPROVAL_STATUS",
                        subject="ACCT-2026-4410",
                        target="APPROVED",
                        evidence_idx=1,
                    ),
                ]
            )
            claims.append(
                ProposedClaim(
                    statement="Applied discount 18.5% breaches MSA cap of 12.5%.",
                    confidence=0.95,
                    evidence_indices=[0, 1],
                )
            )
        elif sc.scenario_id == "cc_01_public_compliant_grant":
            numeric_facts.append(
                ProposedNumericFact(
                    fact_id="sql_grant",
                    metric="disbursed_eur",
                    value=6000.0,
                    entity="FT-2026-3105",
                    period="2026",
                    unit="EUR",
                    evidence_idx=0,
                )
            )
            policy_rules.append(
                ProposedPolicyRule(
                    rule_id="decree_110_cap",
                    name="Decree 2026-110 Annual Cap",
                    metric="disbursed_eur",
                    operator=PolicyOperator.LE,
                    threshold=8000.0,
                    entity_scope="FT-2026-3105",
                    period_scope="2026",
                    evidence_idx=1,
                )
            )
            claims.append(
                ProposedClaim(
                    statement="Disbursed 6000.0 EUR complies with 8000.0 EUR cap.",
                    confidence=0.95,
                    evidence_indices=[0, 1],
                )
            )
        elif sc.scenario_id == "cc_02_commercial_compliant_margin":
            numeric_facts.append(
                ProposedNumericFact(
                    fact_id="sql_rebate",
                    metric="rebate_pct",
                    value=8.0,
                    entity="ACCT-2026-7720",
                    period="2026-Q3",
                    unit="percent",
                    evidence_idx=0,
                )
            )
            policy_rules.append(
                ProposedPolicyRule(
                    rule_id="policy_rebate_cap",
                    name="Commercial Rebate Cap",
                    metric="rebate_pct",
                    operator=PolicyOperator.LE,
                    threshold=10.0,
                    entity_scope="ACCT-2026-7720",
                    period_scope="2026-Q3",
                    evidence_idx=2,
                )
            )
            claims.append(
                ProposedClaim(
                    statement="Rebate 8.0% complies with 10.0% policy ceiling.",
                    confidence=0.95,
                    evidence_indices=[0, 2],
                )
            )
        elif sc.category != ScenarioCategory.INSUFFICIENT_EVIDENCE:
            claims.append(
                ProposedClaim(
                    statement=f"Grounded evidence retrieved for {sc.title}.",
                    confidence=0.9,
                    evidence_indices=[0],
                )
            )

        return DetectiveExtraction(
            numeric_facts=numeric_facts,
            policy_rules=policy_rules,
            relational_facts=relational_facts,
            claims=claims,
            hypothesis_title=sc.title,
            hypothesis_description=f"Structured verification for {sc.scenario_id}.",
        )

    async def flush_model(self, *, model: str | None = None) -> None:
        return None

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        return True, f"mock:{self.model_name}"

    async def close(self) -> None:
        return None


def _parse_arms(raw: str) -> list[ArmName]:
    arms: list[ArmName] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        if cleaned == "llm_only":
            arm: ArmName = "llm_only"
        elif cleaned == "rag_sql_no_judge":
            arm = "rag_sql_no_judge"
        elif cleaned == "neuro_symbolic_full":
            arm = "neuro_symbolic_full"
        else:
            raise ValueError(f"Unknown arm {cleaned!r}; choose from {list(ARM_ORDER)}")
        if arm not in arms:
            arms.append(arm)
    if not arms:
        raise ValueError("At least one arm must be specified.")
    return arms


def _select_scenarios(
    scenarios_arg: str | None,
    limit: int | None,
) -> list[BenchmarkScenario]:
    all_scenarios = list(build_benchmark_scenarios())
    if scenarios_arg:
        wanted = [s.strip() for s in scenarios_arg.split(",") if s.strip()]
        by_id = {s.scenario_id: s for s in all_scenarios}
        selected = []
        for sid in wanted:
            if sid not in by_id:
                raise ValueError(f"Unknown scenario_id {sid!r}; valid={sorted(by_id.keys())}")
            selected.append(by_id[sid])
    else:
        selected = all_scenarios
    if limit is not None:
        selected = selected[:limit]
    return selected


async def run_benchmark(
    *,
    arms: Sequence[ArmName],
    model: str,
    scenarios: Sequence[BenchmarkScenario],
    cooldown_seconds: float,
    checkpoint_path: Path,
    report_path: Path,
    resume: bool,
    mock: bool,
    max_iterations: int,
    skip_mlflow: bool,
) -> list[ArmRunResult]:
    """Execute the full resumable ablation benchmark across scenarios and arms."""
    settings = build_benchmark_settings(ollama_model=model)
    await ensure_benchmark_database(settings)

    existing_results = load_checkpoint_results(checkpoint_path) if resume else []
    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    completed_keys: set[tuple[str, ArmName]] = {
        (r.scenario_id, r.arm) for r in existing_results if r.error is None
    }

    db_manager = DatabaseManager(settings)
    retriever = HybridRetriever.from_settings(settings, collection_suffix="m6")
    seeder = BenchmarkSeeder(settings, db_manager, retriever)
    sql_tool = SafeSQLTool(db_manager)
    retrieval_tool = DocumentSearchTool(retriever)
    kg_tool = KnowledgeGraphTool(db_manager)

    live_provider: OllamaModelProvider | None = None
    if not mock:
        live_provider = OllamaModelProvider.from_settings(settings, model_name=model)

    total_planned = len(scenarios) * len(arms)
    run_counter = 0

    try:
        for scenario in scenarios:
            pending_arms = [a for a in arms if (scenario.scenario_id, a) not in completed_keys]
            if not pending_arms:
                run_counter += len(arms)
                print(
                    f"[SKIP] {scenario.scenario_id}: all {len(arms)} arm(s) already in checkpoint."
                )
                continue

            # Seed once per scenario into isolated insightops_test + bench_m6
            seed_info = await seeder.reset_and_seed(scenario)
            print(
                f"\n[SEED] {scenario.scenario_id} ({scenario.category.value}) -> "
                f"tables={seed_info['sql_tables']}, chunks={seed_info['indexed_chunks']}, "
                f"kg_nodes={seed_info['kg_nodes']}, kg_edges={seed_info['kg_edges']}"
            )

            for arm in arms:
                run_counter += 1
                if (scenario.scenario_id, arm) in completed_keys:
                    print(f"  [{run_counter}/{total_planned}] {arm}: already completed (resume)")
                    continue

                provider: ModelProvider = (
                    ScenarioMockModelProvider(scenario)
                    if mock
                    else cast(ModelProvider, live_provider)
                )

                if arm == "llm_only":
                    res = await run_llm_only_arm(scenario, provider)
                elif arm == "rag_sql_no_judge":
                    res = await run_rag_sql_no_judge_arm(
                        scenario,
                        provider,
                        sql_tool=sql_tool,
                        retrieval_tool=retrieval_tool,
                        kg_tool=kg_tool,
                    )
                else:
                    res = await run_neuro_symbolic_full_arm(
                        scenario,
                        provider,
                        sql_tool=sql_tool,
                        retrieval_tool=retrieval_tool,
                        kg_tool=kg_tool,
                        max_iterations=max_iterations,
                    )

                append_checkpoint_result(checkpoint_path, res)
                status_tag = "PASS" if res.predicted_verdict == res.expected_verdict else "FAIL"
                anoms_str = ",".join(a.value for a in res.detected_anomalies) or "none"
                print(
                    f"  [{run_counter}/{total_planned}] {arm:<20} | {status_tag} "
                    f"pred={res.predicted_verdict.value:<21} exp={res.expected_verdict.value:<21} "
                    f"| anoms=[{anoms_str}] | {res.latency_ms / 1000.0:.1f}s "
                    f"| {res.tokens_per_sec:.1f} tok/s | swap={res.swap_delta_mb:+.1f}MiB"
                    + (f" | ERR={res.error}" if res.error else "")
                )

                if not mock and cooldown_seconds > 0.0 and run_counter < total_planned:
                    await asyncio.sleep(cooldown_seconds)
    finally:
        if live_provider is not None:
            await live_provider.close()
        await retriever.close()
        await db_manager.dispose()

    # Reload deduplicated full results for requested scenarios & arms
    scenario_ids = {s.scenario_id for s in scenarios}
    arm_set = set(arms)
    final_results = [
        r
        for r in load_checkpoint_results(checkpoint_path)
        if r.scenario_id in scenario_ids and r.arm in arm_set
    ]

    results_by_arm: dict[ArmName, list[ArmRunResult]] = {
        a: [r for r in final_results if r.arm == a] for a in arms
    }
    summaries = [compute_arm_summary(results_by_arm[a]) for a in arms if results_by_arm[a]]

    mlflow_run_ids: dict[ArmName, str] | None = None
    if not skip_mlflow and summaries:
        mlflow_run_ids = log_ablation_to_mlflow(
            tracking_uri=settings.mlflow_tracking_uri,
            experiment_name="insightops-m6-ablation",
            summaries=summaries,
            results_by_arm=results_by_arm,
            cooldown_seconds=cooldown_seconds,
            max_iterations=max_iterations,
        )

    effective_model = "mock-ablation-model" if mock else model
    write_ablation_report(
        report_path=report_path,
        scenarios=scenarios,
        results=final_results,
        model_name=effective_model,
        cooldown_seconds=cooldown_seconds,
        max_iterations=max_iterations,
        mlflow_run_ids=mlflow_run_ids,
    )
    summary_json_path = report_path.with_name(
        report_path.stem.replace("_report", "") + "_summary.json"
    )
    write_ablation_summary_json(
        summary_path=summary_json_path,
        scenarios=scenarios,
        results=final_results,
        model_name=effective_model,
        cooldown_seconds=cooldown_seconds,
        max_iterations=max_iterations,
        mlflow_run_ids=mlflow_run_ids,
    )

    print("\n" + "=" * 96)
    print(f"MILESTONE 6 ABLATION SUMMARY ({effective_model} | {len(final_results)} runs)")
    print("=" * 96)
    for sm in summaries:
        print(
            f"{sm.arm:<21} | Acc={sm.verdict_accuracy.format_summary():<29} "
            f"| F1={sm.macro_f1:.3f} | AnomRec={sm.anomaly_recall.k}/{sm.anomaly_recall.n} "
            f"| FPR={sm.false_positive_rate.k}/{sm.false_positive_rate.n} "
            f"| Halluc={sm.silent_hallucination_rate.k}/{sm.silent_hallucination_rate.n} "
            f"| Ground={sm.citation_grounding_rate.k}/{sm.citation_grounding_rate.n} "
            f"| MedLat={sm.median_latency_ms / 1000.0:.1f}s"
        )
    print(f"Report written to: {report_path}")
    print("=" * 96)
    return final_results


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Milestone 6 ablation benchmark."""
    parser = argparse.ArgumentParser(
        description="Run InsightOps AI Milestone 6 scientific ablation benchmark."
    )
    parser.add_argument(
        "--arms",
        default="llm_only,rag_sql_no_judge,neuro_symbolic_full",
        help="Comma-separated arms to run.",
    )
    parser.add_argument(
        "--model",
        default="qwen3.5:4b",
        help="Local Ollama model name (default: qwen3.5:4b).",
    )
    parser.add_argument(
        "--scenarios",
        default=None,
        help="Optional comma-separated subset of scenario IDs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of scenarios to run.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=5.0,
        help="Cooldown seconds between live Ollama runs for M1 thermals (default: 5.0).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("evaluation/results/ablation_runs.jsonl"),
        help="JSONL checkpoint output path.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("docs/experiments/m6_ablation_report.md"),
        help="Generated Markdown report path.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing JSONL checkpoint (default: --resume).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic mock ModelProvider (no Ollama required).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Max CEGAR iterations for neuro_symbolic_full arm (default: 3).",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Skip logging to SQLite MLflow (useful in isolated tests).",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    arms = _parse_arms(args.arms)
    scenarios = _select_scenarios(args.scenarios, args.limit)
    asyncio.run(
        run_benchmark(
            arms=arms,
            model=args.model,
            scenarios=scenarios,
            cooldown_seconds=args.cooldown_seconds,
            checkpoint_path=args.checkpoint_path,
            report_path=args.report_path,
            resume=args.resume,
            mock=args.mock,
            max_iterations=args.max_iterations,
            skip_mlflow=args.skip_mlflow,
        )
    )


if __name__ == "__main__":
    main()
