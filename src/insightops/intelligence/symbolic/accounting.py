"""Deterministic accounting identities, variance conservation, and Simpson's paradox checks."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.symbolic.fact_store import FactStore, NumericFact
from insightops.intelligence.symbolic.models import (
    CounterexampleWitness,
    VerificationFinding,
    VerificationLayer,
    VerificationSeverity,
)


class SegmentVarianceCheck(BaseModel):
    """Input describing aggregate delta vs constituent segment deltas for conservation testing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1, max_length=256)
    total_delta: float
    segment_deltas: dict[str, float] = Field(min_length=1)
    unit: str = Field(default="USD", min_length=1, max_length=64)
    evidence: tuple[EvidenceRef, ...] = ()


class SegmentPeriodPerformance(BaseModel):
    """Two-period numerator/denominator metrics for a single segment (mix-shift analysis)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    segment: str = Field(min_length=1, max_length=256)
    p1_numerator: float
    p1_denominator: float = Field(gt=0.0)
    p2_numerator: float
    p2_denominator: float = Field(gt=0.0)
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)


class SegmentMixShiftDetail(BaseModel):
    """Per-segment rate and volume share contribution between period 1 and period 2."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    segment: str
    p1_rate: float
    p2_rate: float
    rate_delta: float
    p1_weight: float
    p2_weight: float
    weight_delta: float
    rate_contribution: float
    mix_contribution: float
    interaction_contribution: float


class MixShiftDecomposition(BaseModel):
    """Exact aggregate rate vs mix-shift decomposition and Simpson's paradox verdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    p1_aggregate_rate: float
    p2_aggregate_rate: float
    aggregate_delta: float
    rate_effect: float
    mix_effect: float
    interaction_effect: float
    simpsons_paradox_detected: bool
    direction: str
    segments: tuple[SegmentMixShiftDetail, ...]
    finding: VerificationFinding


def _dedup_evidence(*fact_lists: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    seen: set[str] = set()
    out: list[EvidenceRef] = []
    for refs in fact_lists:
        for ref in refs:
            key = str(ref.id)
            if key not in seen:
                seen.add(key)
                out.append(ref)
    return tuple(out)


_TEMPORAL_COL_HINTS: tuple[str, ...] = (
    "period",
    "quarter",
    "month",
    "year",
    "date",
    "time",
    "semester",
    "week",
)
_PERIOD_VALUE_RE = re.compile(r"^(\d{4}(-?(Q[1-4]|[01]\d|S[12]))?|Q[1-4])$", re.IGNORECASE)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def infer_mix_shift_segments_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    evidence: Sequence[EvidenceRef],
) -> list[SegmentPeriodPerformance]:
    """Deterministically detect generic two-period `(segment, period, num <= den)` tables."""
    if len(rows) < 4 or not evidence:
        return []

    columns = list(rows[0].keys())
    str_cols = [
        col
        for col in columns
        if all(isinstance(row.get(col), str) and str(row.get(col)).strip() for row in rows)
    ]
    num_cols = [col for col in columns if all(_is_real_number(row.get(col)) for row in rows)]
    if len(str_cols) < 2 or len(num_cols) < 2:
        return []

    period_col: str | None = None
    for col in str_cols:
        distinct_vals = sorted({str(row[col]).strip() for row in rows})
        if len(distinct_vals) != 2:
            continue
        col_lower = col.lower()
        if any(hint in col_lower for hint in _TEMPORAL_COL_HINTS) or all(
            _PERIOD_VALUE_RE.match(v) for v in distinct_vals
        ):
            period_col = col
            break
    if period_col is None:
        return []

    periods = sorted({str(row[period_col]).strip() for row in rows})
    p1_label, p2_label = periods[0], periods[1]

    segment_col: str | None = None
    for col in str_cols:
        if col == period_col:
            continue
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        by_seg: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            seg = str(row[col]).strip()
            per = str(row[period_col]).strip()
            pair_counts[(seg, per)] += 1
            by_seg[seg].add(per)
        if max(pair_counts.values()) == 1 and sum(len(ps) == 2 for ps in by_seg.values()) >= 2:
            segment_col = col
            break
    if segment_col is None:
        return []

    # Find genuine bounded proportion pair (0 <= numerator <= denominator, denominator > 0)
    candidate_pairs: list[tuple[float, str, str]] = []
    for num_col in num_cols:
        for den_col in num_cols:
            if num_col == den_col:
                continue
            nums = [float(row[num_col]) for row in rows]
            dens = [float(row[den_col]) for row in rows]
            if (
                all(d > 0.0 for d in dens)
                and all(0.0 <= n <= d for n, d in zip(nums, dens, strict=True))
                and any(n < d for n, d in zip(nums, dens, strict=True))
            ):
                candidate_pairs.append((sum(dens), num_col, den_col))
    if not candidate_pairs:
        return []

    candidate_pairs.sort(reverse=True)
    _, best_num_col, best_den_col = candidate_pairs[0]

    by_segment: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for row in rows:
        seg = str(row[segment_col]).strip()
        per = str(row[period_col]).strip()
        by_segment[seg][per] = (float(row[best_num_col]), float(row[best_den_col]))

    ev_tuple = tuple(evidence)
    segments: list[SegmentPeriodPerformance] = []
    for seg in sorted(by_segment):
        per_map = by_segment[seg]
        if p1_label in per_map and p2_label in per_map:
            p1_n, p1_d = per_map[p1_label]
            p2_n, p2_d = per_map[p2_label]
            segments.append(
                SegmentPeriodPerformance(
                    segment=seg,
                    p1_numerator=p1_n,
                    p1_denominator=p1_d,
                    p2_numerator=p2_n,
                    p2_denominator=p2_d,
                    evidence=ev_tuple,
                )
            )
    return segments


class AccountingVerifier:
    """Deterministic verifier for accounting identities, variance conservation, and mix-shift."""

    def __init__(self, *, epsilon: float = 1e-4) -> None:
        if epsilon < 0.0:
            raise ValueError("epsilon must be >= 0.0")
        self._epsilon = epsilon

    @property
    def epsilon(self) -> float:
        """Return configured numerical tolerance."""
        return self._epsilon

    def verify_identities(self, fact_store: FactStore) -> list[VerificationFinding]:
        """Verify compositional accounting identities across all `(entity, period)` groups."""
        grouped: dict[tuple[str, str], dict[str, NumericFact]] = defaultdict(dict)
        for fact in fact_store.numeric_facts:
            key = (fact.entity, fact.period)
            metric_key = fact.metric.lower()
            # Keep the first registered fact per metric for identity checks;
            # cross-source duplicates are audited by EpistemicVerifier.
            grouped[key].setdefault(metric_key, fact)

        findings: list[VerificationFinding] = []
        for (entity, period), metrics in sorted(grouped.items()):
            # 1. Gross Profit = Revenue - COGS
            if {"revenue", "cogs", "gross_profit"}.issubset(metrics):
                findings.append(
                    self._check_difference_identity(
                        rule_name="accounting_gross_profit_identity",
                        entity=entity,
                        period=period,
                        lhs=metrics["gross_profit"],
                        minuend=metrics["revenue"],
                        subtrahend=metrics["cogs"],
                        formula="Gross Profit = Revenue - COGS",
                    )
                )

            # 2. Gross Margin = Gross Profit / Revenue
            if {"revenue", "gross_profit", "gross_margin"}.issubset(metrics):
                findings.append(
                    self._check_ratio_identity(
                        rule_name="accounting_gross_margin_identity",
                        entity=entity,
                        period=period,
                        ratio_fact=metrics["gross_margin"],
                        numerator=metrics["gross_profit"],
                        denominator=metrics["revenue"],
                        formula="Gross Margin = Gross Profit / Revenue",
                    )
                )

            # 3. Operating Profit = Gross Profit - Operating Expenses
            if {"gross_profit", "opex", "operating_profit"}.issubset(metrics):
                findings.append(
                    self._check_difference_identity(
                        rule_name="accounting_operating_profit_identity",
                        entity=entity,
                        period=period,
                        lhs=metrics["operating_profit"],
                        minuend=metrics["gross_profit"],
                        subtrahend=metrics["opex"],
                        formula="Operating Profit = Gross Profit - OpEx",
                    )
                )

            # 4. Budget Balance: Remaining = Allocated - Spent
            if {"allocated_budget", "spent_budget", "remaining_budget"}.issubset(metrics):
                findings.append(
                    self._check_difference_identity(
                        rule_name="accounting_budget_balance_identity",
                        entity=entity,
                        period=period,
                        lhs=metrics["remaining_budget"],
                        minuend=metrics["allocated_budget"],
                        subtrahend=metrics["spent_budget"],
                        formula="Remaining Budget = Allocated Budget - Spent Budget",
                    )
                )

        return findings

    def _check_difference_identity(
        self,
        *,
        rule_name: str,
        entity: str,
        period: str,
        lhs: NumericFact,
        minuend: NumericFact,
        subtrahend: NumericFact,
        formula: str,
    ) -> VerificationFinding:
        expected = minuend.value - subtrahend.value
        delta = lhs.value - expected
        evidence = _dedup_evidence(lhs.evidence, minuend.evidence, subtrahend.evidence)
        if abs(delta) <= self._epsilon:
            return VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name=rule_name,
                passed=True,
                severity=VerificationSeverity.INFO,
                summary=(
                    f"{formula} verified for {entity} ({period}): "
                    f"{lhs.value:.4f} == {minuend.value:.4f} - {subtrahend.value:.4f}"
                ),
                details={
                    "entity": entity,
                    "period": period,
                    "expected": round(expected, 6),
                    "observed": round(lhs.value, 6),
                    "delta": round(delta, 6),
                },
                evidence=evidence,
            )

        repair_hint = (
            f"Recompute {lhs.metric} for {entity} ({period}) using {formula}: "
            f"expected {expected:.4f} ({minuend.value:.4f} - {subtrahend.value:.4f}), "
            f"but observed {lhs.value:.4f} (off by {delta:+.4f})."
        )
        witness = CounterexampleWitness(
            layer=VerificationLayer.ACCOUNTING,
            rule_name=rule_name,
            explanation=(
                f"Accounting identity violation ({formula}) for {entity} ({period}): "
                f"expected {expected:.4f}, observed {lhs.value:.4f}, delta={delta:+.4f} "
                f"(tolerance={self._epsilon})."
            ),
            conflicting_ids=(lhs.fact_id, minuend.fact_id, subtrahend.fact_id),
            expected={lhs.metric: round(expected, 6)},
            observed={
                lhs.metric: round(lhs.value, 6),
                minuend.metric: round(minuend.value, 6),
                subtrahend.metric: round(subtrahend.value, 6),
                "delta": round(delta, 6),
            },
            evidence=evidence,
            repair_hint=repair_hint,
        )
        return VerificationFinding(
            layer=VerificationLayer.ACCOUNTING,
            rule_name=rule_name,
            passed=False,
            severity=VerificationSeverity.VIOLATION,
            summary=witness.explanation,
            details=witness.observed,
            evidence=evidence,
            counterexample=witness,
            repair_hint=repair_hint,
        )

    def _check_ratio_identity(
        self,
        *,
        rule_name: str,
        entity: str,
        period: str,
        ratio_fact: NumericFact,
        numerator: NumericFact,
        denominator: NumericFact,
        formula: str,
    ) -> VerificationFinding:
        evidence = _dedup_evidence(ratio_fact.evidence, numerator.evidence, denominator.evidence)
        if abs(denominator.value) <= 1e-12:
            repair_hint = (
                f"Cannot compute {formula} for {entity} ({period}) because "
                f"{denominator.metric} is zero."
            )
            witness = CounterexampleWitness(
                layer=VerificationLayer.ACCOUNTING,
                rule_name=rule_name,
                explanation=repair_hint,
                conflicting_ids=(ratio_fact.fact_id, denominator.fact_id),
                expected={denominator.metric: "non-zero"},
                observed={denominator.metric: denominator.value},
                evidence=evidence,
                repair_hint=repair_hint,
            )
            return VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name=rule_name,
                passed=False,
                severity=VerificationSeverity.VIOLATION,
                summary=repair_hint,
                details={"entity": entity, "period": period},
                evidence=evidence,
                counterexample=witness,
                repair_hint=repair_hint,
            )

        scale = 100.0 if ratio_fact.unit.lower() in {"%", "pct", "percent"} else 1.0
        expected = (numerator.value / denominator.value) * scale
        delta = ratio_fact.value - expected

        if abs(delta) <= self._epsilon:
            return VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name=rule_name,
                passed=True,
                severity=VerificationSeverity.INFO,
                summary=(
                    f"{formula} verified for {entity} ({period}): "
                    f"{ratio_fact.value:.6f} ({ratio_fact.unit})"
                ),
                details={
                    "entity": entity,
                    "period": period,
                    "expected": round(expected, 6),
                    "observed": round(ratio_fact.value, 6),
                    "delta": round(delta, 6),
                },
                evidence=evidence,
            )

        repair_hint = (
            f"Recompute {ratio_fact.metric} for {entity} ({period}) using {formula}: "
            f"expected {expected:.6f} ({ratio_fact.unit}), observed {ratio_fact.value:.6f} "
            f"(delta={delta:+.6f})."
        )
        witness = CounterexampleWitness(
            layer=VerificationLayer.ACCOUNTING,
            rule_name=rule_name,
            explanation=(
                f"Ratio identity violation ({formula}) for {entity} ({period}): "
                f"expected {expected:.6f} ({ratio_fact.unit}), observed {ratio_fact.value:.6f}, "
                f"delta={delta:+.6f}."
            ),
            conflicting_ids=(ratio_fact.fact_id, numerator.fact_id, denominator.fact_id),
            expected={ratio_fact.metric: round(expected, 6)},
            observed={
                ratio_fact.metric: round(ratio_fact.value, 6),
                numerator.metric: round(numerator.value, 6),
                denominator.metric: round(denominator.value, 6),
                "delta": round(delta, 6),
            },
            evidence=evidence,
            repair_hint=repair_hint,
        )
        return VerificationFinding(
            layer=VerificationLayer.ACCOUNTING,
            rule_name=rule_name,
            passed=False,
            severity=VerificationSeverity.VIOLATION,
            summary=witness.explanation,
            details=witness.observed,
            evidence=evidence,
            counterexample=witness,
            repair_hint=repair_hint,
        )

    def verify_segment_variance_conservation(
        self,
        check: SegmentVarianceCheck,
    ) -> VerificationFinding:
        """Verify `|total_delta - sum(segment_deltas)| <= epsilon`."""
        segment_sum = sum(check.segment_deltas.values())
        residual = check.total_delta - segment_sum
        if abs(residual) <= self._epsilon:
            return VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name="accounting_segment_variance_conservation",
                passed=True,
                severity=VerificationSeverity.INFO,
                summary=(
                    f"Segment variance conservation passed for '{check.label}': "
                    f"total={check.total_delta:+.4f}, sum(segments)={segment_sum:+.4f} "
                    f"({check.unit})."
                ),
                details={
                    "label": check.label,
                    "total_delta": round(check.total_delta, 6),
                    "segment_sum": round(segment_sum, 6),
                    "residual": round(residual, 6),
                },
                evidence=check.evidence,
            )

        repair_hint = (
            f"Segment deltas for '{check.label}' sum to {segment_sum:+.4f} {check.unit}, "
            f"leaving an unexplained residual of {residual:+.4f} {check.unit} against "
            f"total delta {check.total_delta:+.4f}. Check for omitted segments or double counting."
        )
        witness = CounterexampleWitness(
            layer=VerificationLayer.ACCOUNTING,
            rule_name="accounting_segment_variance_conservation",
            explanation=(
                f"Segment variance conservation failed for '{check.label}': "
                f"total_delta={check.total_delta:+.4f} != sum(segments)={segment_sum:+.4f} "
                f"(residual={residual:+.4f}, tolerance={self._epsilon})."
            ),
            conflicting_ids=tuple(sorted(check.segment_deltas.keys())),
            expected={"sum_segment_deltas": round(check.total_delta, 6)},
            observed={
                "total_delta": round(check.total_delta, 6),
                "segment_sum": round(segment_sum, 6),
                "residual": round(residual, 6),
                "segment_deltas": dict(check.segment_deltas),
            },
            evidence=check.evidence,
            repair_hint=repair_hint,
        )
        return VerificationFinding(
            layer=VerificationLayer.ACCOUNTING,
            rule_name="accounting_segment_variance_conservation",
            passed=False,
            severity=VerificationSeverity.VIOLATION,
            summary=witness.explanation,
            details=witness.observed,
            evidence=check.evidence,
            counterexample=witness,
            repair_hint=repair_hint,
        )

    def analyze_mix_shift(
        self,
        label: str,
        segments: Sequence[SegmentPeriodPerformance],
    ) -> MixShiftDecomposition:
        """Compute exact rate vs mix-shift decomposition and flag Simpson's paradox reversals."""
        if not segments:
            raise ValueError("analyze_mix_shift requires at least one SegmentPeriodPerformance")

        total_d1 = sum(s.p1_denominator for s in segments)
        total_d2 = sum(s.p2_denominator for s in segments)
        total_n1 = sum(s.p1_numerator for s in segments)
        total_n2 = sum(s.p2_numerator for s in segments)

        p1_agg = total_n1 / total_d1
        p2_agg = total_n2 / total_d2
        agg_delta = p2_agg - p1_agg

        details: list[SegmentMixShiftDetail] = []
        rate_effect = 0.0
        mix_effect = 0.0
        interaction_effect = 0.0

        for seg in segments:
            r1 = seg.p1_numerator / seg.p1_denominator
            r2 = seg.p2_numerator / seg.p2_denominator
            r_delta = r2 - r1
            w1 = seg.p1_denominator / total_d1
            w2 = seg.p2_denominator / total_d2
            w_delta = w2 - w1

            r_contrib = w1 * r_delta
            m_contrib = w_delta * r1
            i_contrib = w_delta * r_delta

            rate_effect += r_contrib
            mix_effect += m_contrib
            interaction_effect += i_contrib

            details.append(
                SegmentMixShiftDetail(
                    segment=seg.segment,
                    p1_rate=round(r1, 6),
                    p2_rate=round(r2, 6),
                    rate_delta=round(r_delta, 6),
                    p1_weight=round(w1, 6),
                    p2_weight=round(w2, 6),
                    weight_delta=round(w_delta, 6),
                    rate_contribution=round(r_contrib, 6),
                    mix_contribution=round(m_contrib, 6),
                    interaction_contribution=round(i_contrib, 6),
                )
            )

        all_improved = all(d.rate_delta > self._epsilon for d in details)
        all_declined = all(d.rate_delta < -self._epsilon for d in details)
        paradox_neg = all_improved and agg_delta < -self._epsilon
        paradox_pos = all_declined and agg_delta > self._epsilon
        simpsons_paradox = paradox_neg or paradox_pos

        if paradox_neg:
            direction = "segments_improved_aggregate_declined"
        elif paradox_pos:
            direction = "segments_declined_aggregate_improved"
        else:
            direction = "aligned"

        evidence = _dedup_evidence(*(s.evidence for s in segments))

        if simpsons_paradox:
            repair_hint = (
                f"Simpson's Paradox detected in '{label}': aggregate changed by {agg_delta:+.4f} "
                f"despite uniform opposite segment trends (rate_effect={rate_effect:+.4f}, "
                f"mix_effect={mix_effect:+.4f}, interaction={interaction_effect:+.4f}). "
                "Attribute the aggregate shift to segment volume mix-shift rather than "
                "within-segment performance deterioration."
            )
            witness = CounterexampleWitness(
                layer=VerificationLayer.ACCOUNTING,
                rule_name="accounting_simpsons_paradox_mix_shift",
                explanation=(
                    f"Simpson's Paradox ({direction}) in '{label}': aggregate moved "
                    f"{p1_agg:.4f} -> {p2_agg:.4f} ({agg_delta:+.4f}), while rate_effect="
                    f"{rate_effect:+.4f} and mix_effect={mix_effect:+.4f}."
                ),
                conflicting_ids=tuple(d.segment for d in details),
                expected={"aligned_direction": "aggregate matches uniform segment direction"},
                observed={
                    "p1_aggregate_rate": round(p1_agg, 6),
                    "p2_aggregate_rate": round(p2_agg, 6),
                    "aggregate_delta": round(agg_delta, 6),
                    "rate_effect": round(rate_effect, 6),
                    "mix_effect": round(mix_effect, 6),
                    "interaction_effect": round(interaction_effect, 6),
                    "direction": direction,
                },
                evidence=evidence,
                repair_hint=repair_hint,
            )
            finding = VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name="accounting_simpsons_paradox_mix_shift",
                passed=False,
                severity=VerificationSeverity.VIOLATION,
                summary=witness.explanation,
                details=witness.observed,
                evidence=evidence,
                counterexample=witness,
                repair_hint=repair_hint,
            )
        else:
            finding = VerificationFinding(
                layer=VerificationLayer.ACCOUNTING,
                rule_name="accounting_simpsons_paradox_mix_shift",
                passed=True,
                severity=VerificationSeverity.INFO,
                summary=(
                    f"No Simpson's Paradox in '{label}': aggregate {p1_agg:.4f} -> {p2_agg:.4f} "
                    f"(delta={agg_delta:+.4f}, rate_effect={rate_effect:+.4f}, "
                    f"mix_effect={mix_effect:+.4f})."
                ),
                details={
                    "p1_aggregate_rate": round(p1_agg, 6),
                    "p2_aggregate_rate": round(p2_agg, 6),
                    "aggregate_delta": round(agg_delta, 6),
                    "rate_effect": round(rate_effect, 6),
                    "mix_effect": round(mix_effect, 6),
                    "interaction_effect": round(interaction_effect, 6),
                    "direction": direction,
                },
                evidence=evidence,
            )

        return MixShiftDecomposition(
            label=label,
            p1_aggregate_rate=round(p1_agg, 6),
            p2_aggregate_rate=round(p2_agg, 6),
            aggregate_delta=round(agg_delta, 6),
            rate_effect=round(rate_effect, 6),
            mix_effect=round(mix_effect, 6),
            interaction_effect=round(interaction_effect, 6),
            simpsons_paradox_detected=simpsons_paradox,
            direction=direction,
            segments=tuple(details),
            finding=finding,
        )
