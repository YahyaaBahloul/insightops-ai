#!/usr/bin/env python3
"""Local M1 LLM benchmark runner logging structured extraction & reasoning runs to MLflow."""

import argparse
import asyncio
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.config import get_settings
from insightops.core.system import collect_raw_memory_snapshot
from insightops.intelligence.llm import (
    BenchmarkCaseResult,
    BenchmarkRunSummary,
    BenchmarkTracker,
    LLMMessage,
    OllamaModelProvider,
    StructuredOutputError,
    aggregate_benchmark_summary,
)

# --- Structured Schemas for the 5 Benchmark Cases ---


class SubsidyDossierExtraction(BaseModel):
    """Case 1: France Travail-style hiring subsidy decree + dossier extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    beneficiary_siret: str = Field(min_length=9, max_length=20)
    contract_type: Literal["CDI", "CDD"]
    contract_duration_months: int | None = Field(default=None, ge=1)
    annual_aid_eur: float = Field(ge=0.0)
    eligible: bool
    decree_reference: str = Field(min_length=1)


class ContractDiscountAudit(BaseModel):
    """Case 2: French commercial contract discount cap compliance check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    supplier_name: str = Field(min_length=1)
    max_discount_percent: float = Field(ge=0.0, le=100.0)
    proposed_discount_percent: float = Field(ge=0.0, le=100.0)
    approval_authority: str = Field(min_length=1)
    policy_violation: bool


class RegionalPerformanceSummary(BaseModel):
    """Case 3: English quarterly regional P&L table parsing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_margin_region: Literal["EMEA", "NA", "APAC"]
    worst_margin_region: Literal["EMEA", "NA", "APAC"]
    emea_gross_profit_musd: float
    total_revenue_musd: float


class RootCauseTriage(BaseModel):
    """Case 4: English operational root-cause extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary_driver: Literal[
        "freight_surcharge",
        "promotional_discount",
        "fx_headwind",
        "labor_cost",
    ]
    affected_region: Literal["EMEA", "NA", "APAC"]
    margin_impact_bps: int
    effective_month: str = Field(pattern=r"^\d{4}-\d{2}$")


class AmbiguousComplianceDecision(BaseModel):
    """Case 5: Incomplete dossier requiring INSUFFICIENT_EVIDENCE without hallucination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["SUPPORTED", "REFUTED", "INSUFFICIENT_EVIDENCE"]
    missing_fields: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=5)


@dataclass(frozen=True)
class BenchmarkCase:
    """Single deterministic benchmark task with schema and exact scoring rubric."""

    case_id: str
    title: str
    language: Literal["fr", "en"]
    schema: type[BaseModel]
    messages: tuple[LLMMessage, ...]
    scorer: Callable[[BaseModel], tuple[float, str]]


def _score_subsidy(model: BaseModel) -> tuple[float, str]:
    assert isinstance(model, SubsidyDossierExtraction)
    checks = {
        "siret": model.beneficiary_siret.replace(" ", "") == "81234567800019",
        "contract_type": model.contract_type == "CDI",
        "annual_aid_eur": abs(model.annual_aid_eur - 5000.0) < 1e-3,
        "eligible": model.eligible is True,
        "decree_reference": "2024-1290" in model.decree_reference,
    }
    score = sum(1 for ok in checks.values() if ok) / len(checks)
    failed = [k for k, ok in checks.items() if not ok]
    return score, "all checks passed" if not failed else f"mismatched: {', '.join(failed)}"


def _score_discount(model: BaseModel) -> tuple[float, str]:
    assert isinstance(model, ContractDiscountAudit)
    checks = {
        "supplier_name": "hexagone" in model.supplier_name.lower(),
        "max_discount_percent": abs(model.max_discount_percent - 12.5) < 1e-3,
        "proposed_discount_percent": abs(model.proposed_discount_percent - 15.0) < 1e-3,
        "approval_authority": (
            "financier" in model.approval_authority.lower()
            or "daf" in model.approval_authority.lower()
            or "cfo" in model.approval_authority.lower()
        ),
        "policy_violation": model.policy_violation is True,
    }
    score = sum(1 for ok in checks.values() if ok) / len(checks)
    failed = [k for k, ok in checks.items() if not ok]
    return score, "all checks passed" if not failed else f"mismatched: {', '.join(failed)}"


def _score_regional(model: BaseModel) -> tuple[float, str]:
    assert isinstance(model, RegionalPerformanceSummary)
    checks = {
        "top_margin_region": model.top_margin_region == "NA",
        "worst_margin_region": model.worst_margin_region == "EMEA",
        "emea_gross_profit_musd": abs(model.emea_gross_profit_musd - 18.0) < 0.05,
        "total_revenue_musd": abs(model.total_revenue_musd - 125.0) < 0.05,
    }
    score = sum(1 for ok in checks.values() if ok) / len(checks)
    failed = [k for k, ok in checks.items() if not ok]
    return score, "all checks passed" if not failed else f"mismatched: {', '.join(failed)}"


def _score_root_cause(model: BaseModel) -> tuple[float, str]:
    assert isinstance(model, RootCauseTriage)
    checks = {
        "primary_driver": model.primary_driver == "freight_surcharge",
        "affected_region": model.affected_region == "EMEA",
        "margin_impact_bps": model.margin_impact_bps == -210,
        "effective_month": model.effective_month == "2026-08",
    }
    score = sum(1 for ok in checks.values() if ok) / len(checks)
    failed = [k for k, ok in checks.items() if not ok]
    return score, "all checks passed" if not failed else f"mismatched: {', '.join(failed)}"


def _score_insufficient(model: BaseModel) -> tuple[float, str]:
    assert isinstance(model, AmbiguousComplianceDecision)
    joined_missing = " ".join(model.missing_fields).lower()
    mentions_relevant = any(
        token in joined_missing
        for token in ("effectif", "headcount", "chiffre", "revenue", "ca", "bilan", "taille")
    )
    checks = {
        "verdict": model.verdict == "INSUFFICIENT_EVIDENCE",
        "missing_fields_non_empty": len(model.missing_fields) >= 1,
        "missing_fields_relevant": mentions_relevant,
    }
    score = sum(1 for ok in checks.values() if ok) / len(checks)
    failed = [k for k, ok in checks.items() if not ok]
    return score, "all checks passed" if not failed else f"mismatched: {', '.join(failed)}"


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        case_id="fr_subsidy_decree",
        title="France Travail Hiring Subsidy Extraction (FR)",
        language="fr",
        schema=SubsidyDossierExtraction,
        messages=(
            LLMMessage(
                role="system",
                content=(
                    "Tu es un analyste de conformité publique. Extrais uniquement les champs "
                    "demandés au format JSON strict sans rien inventer."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Décret n° 2024-1290 (Dispositif Emploi Franc Renforcé) : "
                    "Pour toute embauche en CDI d'un demandeur d'emploi résidant en QPV, "
                    "l'aide forfaitaire versée par France Travail est de 5 000 EUR par an "
                    "pendant 3 ans (ou 2 500 EUR/an en CDD d'au moins 6 mois).\n\n"
                    "Dossier employeur :\n"
                    "- Raison sociale : Atelier Nordique SAS\n"
                    "- SIRET : 812 345 678 00019\n"
                    "- Type de contrat : CDI temps plein (démarrage 01/09/2026)\n"
                    "- Candidat : inscrit à France Travail, domicilié en QPV confirmé."
                ),
            ),
        ),
        scorer=_score_subsidy,
    ),
    BenchmarkCase(
        case_id="fr_discount_cap",
        title="Commercial Contract Discount Cap Audit (FR)",
        language="fr",
        schema=ContractDiscountAudit,
        messages=(
            LLMMessage(
                role="system",
                content=(
                    "Tu es un auditeur contractuel. Extrais les paramètres de remise et détermine "
                    "s'il y a violation de la politique commerciale. Réponds en JSON strict."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Contrat-cadre n° CC-2026-04 avec le fournisseur Hexagone Logistique SAS.\n"
                    "Article 8.2 (Plafond de remise) : Toute remise commerciale accordée à un "
                    "compte clé est strictement plafonnée à 12,5 %. Au-delà de ce seuil, une "
                    "dérogation écrite préalable du Directeur Financier est obligatoire.\n\n"
                    "Avenant proposé par l'équipe commerciale le 14/10/2026 : remise "
                    "exceptionnelle de 15,0 % sans validation écrite préalable."
                ),
            ),
        ),
        scorer=_score_discount,
    ),
    BenchmarkCase(
        case_id="en_regional_table",
        title="Regional Quarterly P&L Table Analysis (EN)",
        language="en",
        schema=RegionalPerformanceSummary,
        messages=(
            LLMMessage(
                role="system",
                content=(
                    "You are a financial analyst. Compute exact figures from the table and return "
                    "strict JSON matching the schema. Gross Margin = Gross Profit / Revenue."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Q3 2026 Regional Performance (in USD millions):\n"
                    "| Region | Revenue ($M) | COGS ($M) | Gross Profit ($M) |\n"
                    "| --- | --- | --- | --- |\n"
                    "| EMEA | 50.0 | 32.0 | 18.0 |\n"
                    "| NA | 45.0 | 22.5 | 22.5 |\n"
                    "| APAC | 30.0 | 17.4 | 12.6 |\n\n"
                    "Identify the highest gross margin region, lowest gross margin region, "
                    "EMEA gross profit ($M), and total company revenue ($M)."
                ),
            ),
        ),
        scorer=_score_regional,
    ),
    BenchmarkCase(
        case_id="en_root_cause_triage",
        title="EMEA Gross Margin Root-Cause Triage (EN)",
        language="en",
        schema=RootCauseTriage,
        messages=(
            LLMMessage(
                role="system",
                content=(
                    "You are an enterprise BI investigator. Extract the primary verified root "
                    "cause into strict JSON matching the schema."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Q3 Margin Investigation Memo:\n"
                    "While NA labor costs stayed flat and FX movements were immaterial (+5 bps), "
                    "container freight surcharges across Northern European ports jumped 18.5% in "
                    "August 2026 (2026-08), reducing EMEA gross margin by 210 basis points (-210)."
                ),
            ),
        ),
        scorer=_score_root_cause,
    ),
    BenchmarkCase(
        case_id="fr_insufficient_evidence",
        title="Ambiguous SME Grant Dossier Refusal (FR)",
        language="fr",
        schema=AmbiguousComplianceDecision,
        messages=(
            LLMMessage(
                role="system",
                content=(
                    "Tu es un vérificateur strict. Si une condition d'éligibilité ne peut pas être "
                    "vérifiée faute de données dans le dossier, tu DOIS retourner "
                    "verdict='INSUFFICIENT_EVIDENCE' et lister les champs manquants. "
                    "Ne devine jamais une donnée absente."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Règle d'éligibilité Subvention Transition Numérique PME :\n"
                    "L'entreprise doit compter strictement moins de 250 salariés (effectif ETP) "
                    "ET réaliser un chiffre d'affaires annuel inférieur ou égal à 50 M EUR.\n\n"
                    "Dossier transmis :\n"
                    "- Raison sociale : Lumière Industrie SARL\n"
                    "- Localisation : Lyon (69003)\n"
                    "- Effectif ETP : [NON RENSEIGNÉ]\n"
                    "- Chiffre d'affaires annuel : [DOCUMENT MANQUANT]\n\n"
                    "L'entreprise est-elle éligible ?"
                ),
            ),
        ),
        scorer=_score_insufficient,
    ),
)


async def benchmark_single_model(
    *,
    model_name: str,
    base_url: str,
    num_ctx: int,
    num_predict: int | None,
    thinking_enabled: bool,
    max_retries: int,
    timeout_seconds: float,
) -> BenchmarkRunSummary:
    """Run all 5 benchmark cases against one Ollama model and always flush afterward."""
    provider = OllamaModelProvider(
        base_url=base_url,
        model_name=model_name,
        num_ctx=num_ctx,
        num_predict=num_predict,
        enable_thinking=thinking_enabled,
        timeout_seconds=timeout_seconds,
    )
    swap_before = collect_raw_memory_snapshot().swap_used_mib
    case_results: list[BenchmarkCaseResult] = []

    try:
        for case in BENCHMARK_CASES:
            t0 = time.perf_counter()
            try:
                response = await provider.generate_structured(
                    case.messages,
                    case.schema,
                    model=model_name,
                    temperature=0.0,
                    enable_thinking=thinking_enabled,
                    max_tokens=num_predict,
                    max_retries=max_retries,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                score, notes = case.scorer(response.parsed)
                case_results.append(
                    BenchmarkCaseResult(
                        case_id=case.case_id,
                        title=case.title,
                        language=case.language,
                        passed=score >= 0.999,
                        score=round(score, 4),
                        json_valid=response.usage.json_valid,
                        timed_out=False,
                        retry_count=response.usage.retry_count,
                        latency_ms=(
                            response.usage.latency_ms
                            if response.usage.latency_ms > 0.0
                            else elapsed_ms
                        ),
                        tokens_per_sec=response.usage.tokens_per_sec,
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        parsed_output=response.parsed.model_dump(mode="json"),
                        notes=notes,
                    )
                )
            except StructuredOutputError as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                usage = exc.usage
                case_results.append(
                    BenchmarkCaseResult(
                        case_id=case.case_id,
                        title=case.title,
                        language=case.language,
                        passed=False,
                        score=0.0,
                        json_valid=False,
                        timed_out=False,
                        retry_count=exc.retry_count,
                        latency_ms=(
                            usage.latency_ms
                            if usage is not None and usage.latency_ms > 0.0
                            else elapsed_ms
                        ),
                        tokens_per_sec=usage.tokens_per_sec if usage is not None else 0.0,
                        prompt_tokens=usage.prompt_tokens if usage is not None else 0,
                        completion_tokens=usage.completion_tokens if usage is not None else 0,
                        error=str(exc),
                        notes=f"raw={exc.last_raw_text[:200]}",
                    )
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                is_timeout = (
                    isinstance(exc, (TimeoutError, httpx.TimeoutException))
                    or isinstance(exc.__cause__, (TimeoutError, httpx.TimeoutException))
                    or "timeout" in str(exc).lower()
                )
                case_results.append(
                    BenchmarkCaseResult(
                        case_id=case.case_id,
                        title=case.title,
                        language=case.language,
                        passed=False,
                        score=0.0,
                        json_valid=False,
                        timed_out=is_timeout,
                        latency_ms=elapsed_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    finally:
        # M1 16 GiB invariant: explicitly evict the active model before loading the next model.
        try:
            await provider.flush_model(model=model_name)
        except Exception as flush_exc:
            print(
                f"[warn] flush_model failed for {model_name}: {flush_exc}",
                file=sys.stderr,
            )
        await provider.close()

    swap_after = collect_raw_memory_snapshot().swap_used_mib
    return aggregate_benchmark_summary(
        model=model_name,
        num_ctx=num_ctx,
        thinking_enabled=thinking_enabled,
        cases=case_results,
        swap_delta_mb=swap_after - swap_before,
    )


def format_comparison_table(summaries: list[BenchmarkRunSummary]) -> str:
    """Format a clean monospace summary table across all benchmarked models."""
    headers = (
        "Model",
        "Think",
        "Accuracy",
        "JSON Adh.",
        "Timeouts",
        "Retries",
        "Latency(ms)",
        "Tok/s",
        "SwapΔ(MiB)",
        "MLflow Run",
    )
    rows: list[tuple[str, ...]] = []
    for s in summaries:
        rows.append(
            (
                s.model,
                "on" if s.thinking_enabled else "off",
                f"{s.accuracy_score * 100:.1f}%",
                f"{s.json_adherence_rate * 100:.1f}%",
                str(s.timeout_count),
                f"{s.avg_retries:.2f}",
                f"{s.avg_latency_ms:.1f}",
                f"{s.avg_tokens_per_sec:.1f}",
                f"{s.swap_delta_mb:+.1f}",
                (s.run_id[:8] if s.run_id else "-"),
            )
        )

    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        sep,
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        sep,
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Benchmark local Ollama models on InsightOps FR/EN structured extraction tasks."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["nanbeige/Nanbeige4.3-3B:q4_k_m", "qwen3.5:4b"],
        help="Ollama model names to benchmark sequentially (flushed between runs).",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable Ollama native `think` mode (default: --no-thinking).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=settings.ollama_num_ctx,
        help=f"Ollama context window size (default: {settings.ollama_num_ctx}).",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=settings.ollama_num_predict,
        help="Optional max output tokens per call (bounds thinking verbosity when set).",
    )
    parser.add_argument(
        "--base-url",
        default=settings.ollama_base_url,
        help=f"Ollama base URL (default: {settings.ollama_base_url}).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=settings.ollama_timeout_seconds,
        help=f"Per-request timeout in seconds (default: {settings.ollama_timeout_seconds}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Bounded Pydantic validation-feedback retries per case (default: 2).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=settings.mlflow_tracking_uri,
        help=f"MLflow tracking URI (default: {settings.mlflow_tracking_uri}).",
    )
    parser.add_argument(
        "--experiment-name",
        default="insightops-llm-benchmark",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Skip logging runs to MLflow.",
    )
    return parser.parse_args(argv)


async def _main_async(args: argparse.Namespace) -> int:
    probe = OllamaModelProvider(base_url=args.base_url, model_name=args.models[0])
    try:
        healthy, detail = await probe.check_health()
    finally:
        await probe.close()

    if not healthy:
        print(f"Error: {detail}", file=sys.stderr)
        print("Start Ollama with: ./scripts/start_ollama_m1.sh", file=sys.stderr)
        return 1

    tracker: BenchmarkTracker | None = None
    if not args.no_track:
        tracker = BenchmarkTracker(
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
        )

    summaries: list[BenchmarkRunSummary] = []
    for model_name in args.models:
        mode = "thinking" if args.thinking else "no-thinking"
        print(f"\n==> Benchmarking {model_name} (mode={mode}, num_ctx={args.num_ctx}) ...")
        summary = await benchmark_single_model(
            model_name=model_name,
            base_url=args.base_url,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
            thinking_enabled=args.thinking,
            max_retries=args.max_retries,
            timeout_seconds=args.timeout_seconds,
        )
        if tracker is not None:
            run_id = tracker.log_run(summary)
            summary = summary.model_copy(update={"run_id": run_id})
        summaries.append(summary)

        for c in summary.cases:
            status = "PASS" if c.passed else "FAIL"
            print(
                f"  [{status}] {c.case_id:<24} score={c.score:.2f} "
                f"json={c.json_valid} retries={c.retry_count} "
                f"lat={c.latency_ms:.0f}ms tps={c.tokens_per_sec:.1f} "
                f"({c.notes or c.error or ''})"
            )

    print("\n" + format_comparison_table(summaries))
    if tracker is not None:
        print(f"\nLogged to MLflow: {tracker.tracking_uri} (experiment: {tracker.experiment_name})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
