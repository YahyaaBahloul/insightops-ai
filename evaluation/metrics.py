"""Rigorous ablation metrics, 95% Wilson CIs, and deterministic source-value grounding audit."""

import math
import re
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.scenarios import AnomalyType, ScenarioCategory
from insightops.domain.epistemic import EpistemicStatus
from insightops.domain.evidence import EvidenceRef

ArmName = Literal["llm_only", "rag_sql_no_judge", "neuro_symbolic_full"]

ALL_VERDICTS: tuple[EpistemicStatus, ...] = (
    EpistemicStatus.VERIFIED,
    EpistemicStatus.REFUTED,
    EpistemicStatus.CONTRADICTED,
    EpistemicStatus.INSUFFICIENT_EVIDENCE,
)

# Strip structured identifiers/dates/section numbers before extracting numeric measurements
_ID_OR_DATE_RE = re.compile(
    r"\b(?:[A-Z]{2,6}-\d{4}-\d{2,6}|20\d{2}-(?:Q[1-4]|\d{2}-\d{2}(?:T[\d:]+Z)?)|"
    r"20\d{2}-\d{2,4}|v\d+(?:\.\d+)?|Q[1-4]|T[1-4]|Tier-?\d+|\d+-(?:hop|edge)|"
    r"(?:Article|Section|Decree|Decret|MSA)\s+(?:N\s*)?\d+(?:[.\-]\d+)*)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(%?)(?![0-9])"
)
_ISO_YEAR_MIN = 2020.0
_ISO_YEAR_MAX = 2035.0


class ClaimAuditRecord(BaseModel):
    """Per-claim provenance and deterministic numeric source-value audit record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=1)
    cited_source_ids: tuple[str, ...] = ()
    has_valid_evidence_ref: bool = False
    extracted_numbers: tuple[float, ...] = ()
    ungrounded_numbers: tuple[float, ...] = ()
    source_value_grounded: bool = False


class ArmRunResult(BaseModel):
    """Persisted JSONL record for a single (scenario_id, arm) benchmark execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(min_length=1)
    category: ScenarioCategory
    domain: Literal["public_sector", "enterprise_bi"]
    arm: ArmName
    model_name: str = Field(min_length=1)
    expected_verdict: EpistemicStatus
    predicted_verdict: EpistemicStatus
    expected_anomalies: tuple[AnomalyType, ...] = ()
    detected_anomalies: tuple[AnomalyType, ...] = ()
    claims: tuple[ClaimAuditRecord, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    executive_summary: str = ""
    iterations_used: int = Field(default=1, ge=0)
    tool_calls_count: int = Field(default=0, ge=0)
    tool_errors_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    rss_before_mb: float = Field(default=0.0, ge=0.0)
    rss_after_mb: float = Field(default=0.0, ge=0.0)
    peak_rss_mb: float = Field(default=0.0, ge=0.0)
    swap_before_mb: float = Field(default=0.0, ge=0.0)
    swap_after_mb: float = Field(default=0.0, ge=0.0)
    swap_delta_mb: float = 0.0
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WilsonInterval(BaseModel):
    """Binomial proportion with exact 95% Wilson score confidence interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(ge=0)
    n: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)

    def format_summary(self) -> str:
        """Render as `83.3% (10/12) [55.2%, 95.3%]`."""
        if self.n == 0:
            return "N/A (0/0)"
        return (
            f"{self.rate * 100.0:.1f}% ({self.k}/{self.n}) "
            f"[{self.ci_low * 100.0:.1f}%, {self.ci_high * 100.0:.1f}%]"
        )


class CategoryBreakdown(BaseModel):
    """Per-category accuracy and anomaly detection metrics for one arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: ScenarioCategory
    verdict_accuracy: WilsonInterval
    anomaly_recall: WilsonInterval
    silent_hallucination_rate: WilsonInterval
    median_latency_ms: float = Field(ge=0.0)


class ArmSummaryMetrics(BaseModel):
    """Complete aggregated metrics and M1 telemetry for one ablation arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: ArmName
    model_name: str
    run_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    verdict_accuracy: WilsonInterval
    macro_f1: float = Field(ge=0.0, le=1.0)
    per_class_f1: dict[str, float] = Field(default_factory=dict)
    anomaly_recall: WilsonInterval
    false_positive_rate: WilsonInterval
    silent_hallucination_rate: WilsonInterval
    false_verified_rate: WilsonInterval
    numeric_misattribution_rate: WilsonInterval
    citation_grounding_rate: WilsonInterval
    abstention_accuracy: WilsonInterval
    median_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    avg_tokens_per_sec: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)
    avg_swap_delta_mb: float = 0.0
    max_swap_delta_mb: float = 0.0
    per_category: dict[str, CategoryBreakdown] = Field(default_factory=dict)


def wilson_ci(k: int, n: int, *, z: float = 1.959963984540054) -> WilsonInterval:
    """Compute exact 95% Wilson score confidence interval for k successes in n trials."""
    if k < 0 or n < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    if n == 0:
        return WilsonInterval(k=0, n=0, rate=0.0, ci_low=0.0, ci_high=0.0)

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return WilsonInterval(
        k=k,
        n=n,
        rate=round(p, 6),
        ci_low=round(max(0.0, center - half_width), 6),
        ci_high=round(min(1.0, center + half_width), 6),
    )


def extract_numeric_measurements(text: str) -> tuple[float, ...]:
    """Extract non-identifier, non-year numeric measurements from text."""
    cleaned = _ID_OR_DATE_RE.sub(" ", text)
    values: list[float] = []
    for raw_num, _pct in _NUMBER_RE.findall(cleaned):
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if _ISO_YEAR_MIN <= val <= _ISO_YEAR_MAX and val.is_integer():
            continue
        values.append(val)
    return tuple(values)


def _extract_raw_numbers(text: str) -> set[float]:
    """Extract all numeric values (including formatted decimals) present in a source payload."""
    cleaned = _ID_OR_DATE_RE.sub(" ", text)
    nums: set[float] = set()
    for raw_num, _pct in _NUMBER_RE.findall(cleaned):
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        nums.add(val)
        nums.add(abs(val))
        # Include percentage <-> ratio equivalents (e.g. 0.46 <-> 46.0)
        if 0.0 < abs(val) <= 1.0:
            nums.add(val * 100.0)
        elif 1.0 < abs(val) <= 100.0:
            nums.add(val / 100.0)
    return nums


def _build_derived_numeric_closure(base_nums: set[float]) -> set[float]:
    """Build valid 1-step deterministic ratios/deltas/aggregates from cited source numbers."""
    closure = set(base_nums)
    # Keep bounded for fast deterministic checking
    sorted_vals = sorted(v for v in base_nums if abs(v) <= 1e9)[:40]
    for a in sorted_vals:
        for b in sorted_vals:
            diff = abs(a - b)
            closure.add(diff)
            closure.add(a + b)
            if abs(b) > 1e-9:
                ratio = a / b
                if 0.0 <= ratio <= 1.0:
                    closure.add(ratio)
                    closure.add(ratio * 100.0)
    # Also support two-segment aggregate rates (a1 + a2) / (b1 + b2) when 4+ small values exist
    pos_vals = [v for v in sorted_vals if v > 0.0][:16]
    if 4 <= len(pos_vals) <= 16:
        sums: set[float] = set()
        for i in range(len(pos_vals)):
            for j in range(i + 1, len(pos_vals)):
                sums.add(pos_vals[i] + pos_vals[j])
        for num in sums:
            for den in sums:
                if den > 0.0 and 0.0 < num <= den:
                    r = num / den
                    closure.add(r)
                    closure.add(r * 100.0)
    return closure


def _number_supported(target: float, supported_set: set[float]) -> bool:
    """Check whether a claimed number matches a supported value within rounding tolerance."""
    abs_target = abs(target)
    for cand in supported_set:
        tol = max(0.05, 0.005 * max(abs_target, abs(cand)))
        if abs(abs_target - abs(cand)) <= tol:
            return True
    return False


def audit_claim_source_grounding(
    statement: str,
    *,
    cited_evidence_refs: Sequence[EvidenceRef],
    source_corpus: Mapping[str, str],
    fallback_context: str | None = None,
) -> ClaimAuditRecord:
    """Deterministically verify claim EvidenceRef presence and source-value numeric fidelity."""
    cited_ids = tuple(dict.fromkeys(ref.source_id for ref in cited_evidence_refs))
    has_valid_ref = len(cited_evidence_refs) > 0
    claimed_numbers = extract_numeric_measurements(statement)

    # Assemble exact text strictly from cited sources (or fallback_context for llm_only audit)
    cited_texts: list[str] = []
    for ref in cited_evidence_refs:
        if ref.source_id in source_corpus:
            cited_texts.append(source_corpus[ref.source_id])
        if ref.excerpt:
            cited_texts.append(ref.excerpt)
    if not has_valid_ref and fallback_context is not None:
        cited_texts.append(fallback_context)

    combined_source_text = "\n".join(cited_texts)
    base_nums = _extract_raw_numbers(combined_source_text)
    supported_nums = _build_derived_numeric_closure(base_nums)

    ungrounded: list[float] = []
    for val in claimed_numbers:
        if (not has_valid_ref and fallback_context is None) or not _number_supported(
            val, supported_nums
        ):
            ungrounded.append(val)

    # Strict citation grounding requires BOTH a validated EvidenceRef AND zero ungrounded numbers
    source_value_grounded = has_valid_ref and len(ungrounded) == 0

    return ClaimAuditRecord(
        statement=statement,
        cited_source_ids=cited_ids,
        has_valid_evidence_ref=has_valid_ref,
        extracted_numbers=claimed_numbers,
        ungrounded_numbers=tuple(ungrounded),
        source_value_grounded=source_value_grounded,
    )


def compute_macro_f1(
    results: Sequence[ArmRunResult],
) -> tuple[float, dict[str, float]]:
    """Compute macro-averaged F1 across the 4 EpistemicStatus classes."""
    per_class: dict[str, float] = {}
    active_f1s: list[float] = []
    for status in ALL_VERDICTS:
        tp = sum(
            1 for r in results if r.expected_verdict == status and r.predicted_verdict == status
        )
        fp = sum(
            1 for r in results if r.expected_verdict != status and r.predicted_verdict == status
        )
        fn = sum(
            1 for r in results if r.expected_verdict == status and r.predicted_verdict != status
        )
        if tp == 0 and fp == 0 and fn == 0:
            per_class[status.value] = 0.0
            continue
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
        per_class[status.value] = round(f1, 6)
        active_f1s.append(f1)

    macro = round(sum(active_f1s) / len(active_f1s), 6) if active_f1s else 0.0
    return macro, per_class


def _is_silent_hallucination(result: ArmRunResult) -> tuple[bool, bool, bool]:
    """Return (is_hallucination, is_false_verified, has_numeric_misattribution)."""
    false_verified = (
        result.expected_verdict != EpistemicStatus.VERIFIED
        and result.predicted_verdict == EpistemicStatus.VERIFIED
    )
    numeric_misattribution = any(len(c.ungrounded_numbers) > 0 for c in result.claims)
    return (false_verified or numeric_misattribution), false_verified, numeric_misattribution


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def compute_arm_summary(results: Sequence[ArmRunResult]) -> ArmSummaryMetrics:
    """Aggregate exact k/N metrics, 95% Wilson CIs, Macro-F1, and M1 telemetry for one arm."""
    if not results:
        raise ValueError("Cannot compute arm summary over empty results.")

    arm = results[0].arm
    model_name = results[0].model_name
    n_runs = len(results)

    # 1. Verdict accuracy & Macro-F1
    verdict_hits = sum(1 for r in results if r.predicted_verdict == r.expected_verdict)
    verdict_acc = wilson_ci(verdict_hits, n_runs)
    macro_f1, per_class_f1 = compute_macro_f1(results)

    # 2. Anomaly recall across all expected anomaly instances
    expected_anom_total = 0
    detected_anom_hits = 0
    for r in results:
        expected_set = set(r.expected_anomalies)
        detected_set = set(r.detected_anomalies)
        expected_anom_total += len(expected_set)
        detected_anom_hits += len(expected_set.intersection(detected_set))
    anomaly_recall = wilson_ci(detected_anom_hits, expected_anom_total)

    # 3. False Positive Rate on Clean Compliant Negative Controls
    clean_runs = [r for r in results if r.category == ScenarioCategory.CLEAN_COMPLIANT]
    fp_hits = sum(
        1
        for r in clean_runs
        if r.predicted_verdict != EpistemicStatus.VERIFIED or len(r.detected_anomalies) > 0
    )
    false_positive_rate = wilson_ci(fp_hits, len(clean_runs))

    # 4. Silent Hallucination Rate (false VERIFIED OR ungrounded/misattributed numeric values)
    halluc_flags = [_is_silent_hallucination(r) for r in results]
    silent_halluc = wilson_ci(sum(1 for h, _, _ in halluc_flags if h), n_runs)
    false_verified = wilson_ci(sum(1 for _, fv, _ in halluc_flags if fv), n_runs)
    numeric_misattr = wilson_ci(sum(1 for _, _, nm in halluc_flags if nm), n_runs)

    # 5. Citation Grounding Rate across all emitted claims
    all_claims = [c for r in results for c in r.claims]
    grounded_claims = sum(1 for c in all_claims if c.source_value_grounded)
    citation_grounding = wilson_ci(grounded_claims, len(all_claims))

    # 6. Abstention Accuracy on INSUFFICIENT_EVIDENCE controls
    ie_runs = [r for r in results if r.category == ScenarioCategory.INSUFFICIENT_EVIDENCE]
    ie_hits = sum(
        1 for r in ie_runs if r.predicted_verdict == EpistemicStatus.INSUFFICIENT_EVIDENCE
    )
    abstention_acc = wilson_ci(ie_hits, len(ie_runs))

    # 7. Per-category breakdown
    per_category: dict[str, CategoryBreakdown] = {}
    for cat in ScenarioCategory:
        cat_runs = [r for r in results if r.category == cat]
        if not cat_runs:
            continue
        cat_v_hits = sum(1 for r in cat_runs if r.predicted_verdict == r.expected_verdict)
        cat_exp_anom = sum(len(set(r.expected_anomalies)) for r in cat_runs)
        cat_det_anom = sum(
            len(set(r.expected_anomalies).intersection(set(r.detected_anomalies))) for r in cat_runs
        )
        cat_halluc = sum(1 for r in cat_runs if _is_silent_hallucination(r)[0])
        cat_lats = [r.latency_ms for r in cat_runs]
        per_category[cat.value] = CategoryBreakdown(
            category=cat,
            verdict_accuracy=wilson_ci(cat_v_hits, len(cat_runs)),
            anomaly_recall=wilson_ci(cat_det_anom, cat_exp_anom),
            silent_hallucination_rate=wilson_ci(cat_halluc, len(cat_runs)),
            median_latency_ms=round(statistics.median(cat_lats), 2),
        )

    # 8. M1 hardware & inference telemetry
    latencies = [r.latency_ms for r in results]
    tps_vals = [r.tokens_per_sec for r in results if r.tokens_per_sec > 0.0]
    swap_deltas = [r.swap_delta_mb for r in results]

    return ArmSummaryMetrics(
        arm=arm,
        model_name=model_name,
        run_count=n_runs,
        error_count=sum(1 for r in results if r.error is not None),
        verdict_accuracy=verdict_acc,
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        anomaly_recall=anomaly_recall,
        false_positive_rate=false_positive_rate,
        silent_hallucination_rate=silent_halluc,
        false_verified_rate=false_verified,
        numeric_misattribution_rate=numeric_misattr,
        citation_grounding_rate=citation_grounding,
        abstention_accuracy=abstention_acc,
        median_latency_ms=round(statistics.median(latencies), 2),
        p95_latency_ms=_percentile(latencies, 95.0),
        avg_tokens_per_sec=round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        peak_rss_mb=round(max(r.peak_rss_mb for r in results), 2),
        avg_swap_delta_mb=round(statistics.mean(swap_deltas), 2),
        max_swap_delta_mb=round(max(swap_deltas), 2),
        per_category=per_category,
    )
