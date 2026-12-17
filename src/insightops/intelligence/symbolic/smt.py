"""Z3 SMT linear/boolean constraint verification with minimal UNSAT core extraction."""

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal, Self

import z3
from pydantic import BaseModel, ConfigDict, Field, model_validator

from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.symbolic.fact_store import FactStore, NumericFact, PolicyOperator
from insightops.intelligence.symbolic.models import (
    CounterexampleWitness,
    VerificationFinding,
    VerificationLayer,
    VerificationSeverity,
)


def _to_z3_rational(value: float) -> Any:
    frac = Fraction(str(value))
    return z3.Q(frac.numerator, frac.denominator)


def _dedup_evidence(*collections: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    seen: set[str] = set()
    out: list[EvidenceRef] = []
    for refs in collections:
        for ref in refs:
            key = str(ref.id)
            if key not in seen:
                seen.add(key)
                out.append(ref)
    return tuple(out)


class LinearTerm(BaseModel):
    """Single `coeff * var` term in a linear Z3 constraint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    var: str = Field(min_length=1, max_length=256)
    coeff: float = 1.0


class LinearConstraint(BaseModel):
    """Tracked linear real-arithmetic constraint `sum(coeff_i * var_i) <op> rhs`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    constraint_id: str = Field(min_length=1, max_length=256)
    terms: tuple[LinearTerm, ...] = Field(min_length=1)
    operator: Literal["==", "<=", "<", ">=", ">"]
    rhs: float
    description: str = Field(default="", max_length=2000)
    evidence: tuple[EvidenceRef, ...] = ()


class BoolConstraint(BaseModel):
    """Tracked boolean logic constraint over named boolean decision variables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    constraint_id: str = Field(min_length=1, max_length=256)
    kind: Literal[
        "assert_true",
        "assert_false",
        "implies",
        "mutually_exclusive",
        "at_least_one",
    ]
    variables: tuple[str, ...] = Field(min_length=1)
    description: str = Field(default="", max_length=2000)
    evidence: tuple[EvidenceRef, ...] = ()

    @model_validator(mode="after")
    def _validate_arity(self) -> Self:
        if self.kind in {"assert_true", "assert_false"} and len(self.variables) != 1:
            raise ValueError(f"BoolConstraint '{self.kind}' requires exactly 1 variable")
        if self.kind == "implies" and len(self.variables) != 2:
            raise ValueError(
                "BoolConstraint 'implies' requires exactly 2 variables (premise, conclusion)"
            )
        if self.kind in {"mutually_exclusive", "at_least_one"} and len(self.variables) < 2:
            raise ValueError(f"BoolConstraint '{self.kind}' requires at least 2 variables")
        return self


class SMTVerificationResult(BaseModel):
    """Result of Z3 constraint solving including satisfying model or minimal UNSAT core."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["sat", "unsat", "unknown"]
    model_assignment: dict[str, float | bool] = Field(default_factory=dict)
    minimal_unsat_core: tuple[str, ...] = ()
    finding: VerificationFinding


class Z3ConstraintSolver:
    """Deterministic Z3 SMT verifier with tracked assertions and minimal UNSAT core witnesses."""

    def __init__(self, *, timeout_ms: int = 2000) -> None:
        if timeout_ms < 1:
            raise ValueError("timeout_ms must be >= 1")
        self._timeout_ms = timeout_ms

    def verify(
        self,
        *,
        linear_constraints: Sequence[LinearConstraint] = (),
        bool_constraints: Sequence[BoolConstraint] = (),
        label: str = "smt_constraint_system",
    ) -> SMTVerificationResult:
        """Solve linear + boolean constraints and return model or minimal UNSAT core witness."""
        if not linear_constraints and not bool_constraints:
            finding = VerificationFinding(
                layer=VerificationLayer.SMT,
                rule_name=label,
                passed=True,
                severity=VerificationSeverity.INFO,
                summary="No SMT constraints supplied; trivially satisfiable.",
                details={"constraint_count": 0},
            )
            return SMTVerificationResult(status="sat", finding=finding)

        solver = z3.Solver()
        solver.set(":core.minimize", True)
        solver.set("timeout", self._timeout_ms)

        real_vars: dict[str, Any] = {}
        bool_vars: dict[str, Any] = {}
        descriptions: dict[str, str] = {}
        evidence_by_id: dict[str, tuple[EvidenceRef, ...]] = {}

        def _get_real(name: str) -> Any:
            if name not in real_vars:
                real_vars[name] = z3.Real(name)
            return real_vars[name]

        def _get_bool(name: str) -> Any:
            if name not in bool_vars:
                bool_vars[name] = z3.Bool(name)
            return bool_vars[name]

        for lc in linear_constraints:
            if lc.constraint_id in descriptions:
                raise ValueError(f"Duplicate SMT constraint_id: {lc.constraint_id}")
            descriptions[lc.constraint_id] = lc.description or self._format_linear(lc)
            evidence_by_id[lc.constraint_id] = lc.evidence

            lhs = z3.Sum([_to_z3_rational(t.coeff) * _get_real(t.var) for t in lc.terms])
            rhs = _to_z3_rational(lc.rhs)
            expr = self._build_comparison(lhs, lc.operator, rhs)
            solver.assert_and_track(expr, lc.constraint_id)

        for bc in bool_constraints:
            if bc.constraint_id in descriptions:
                raise ValueError(f"Duplicate SMT constraint_id: {bc.constraint_id}")
            descriptions[bc.constraint_id] = (
                bc.description or f"{bc.kind}({', '.join(bc.variables)})"
            )
            evidence_by_id[bc.constraint_id] = bc.evidence

            expr = self._build_bool_expr(bc, _get_bool)
            solver.assert_and_track(expr, bc.constraint_id)

        outcome = solver.check()

        if outcome == z3.sat:
            model = solver.model()
            assignment: dict[str, float | bool] = {}
            for name, var in real_vars.items():
                val = model.eval(var, model_completion=True)
                assignment[name] = self._z3_real_to_float(val)
            for name, var in bool_vars.items():
                val = model.eval(var, model_completion=True)
                assignment[name] = bool(z3.is_true(val))

            all_ev = _dedup_evidence(*evidence_by_id.values())
            finding = VerificationFinding(
                layer=VerificationLayer.SMT,
                rule_name=label,
                passed=True,
                severity=VerificationSeverity.INFO,
                summary=(
                    f"Z3 SMT system '{label}' is SAT "
                    f"({len(linear_constraints)} linear, {len(bool_constraints)} boolean)."
                ),
                details={"status": "sat", "assignment": assignment},
                evidence=all_ev,
            )
            return SMTVerificationResult(
                status="sat",
                model_assignment=assignment,
                finding=finding,
            )

        if outcome == z3.unsat:
            core_ids = tuple(sorted(str(atom) for atom in solver.unsat_core()))
            core_details = {cid: descriptions.get(cid, cid) for cid in core_ids}
            core_evidence = _dedup_evidence(*(evidence_by_id.get(cid, ()) for cid in core_ids))
            reasons = "; ".join(f"[{cid}] {desc}" for cid, desc in core_details.items())
            repair_hint = (
                f"Minimal conflicting constraint set ({len(core_ids)} constraints): {reasons}. "
                "Revise or drop at least one conflicting assumption/fact in this minimal core."
            )
            witness = CounterexampleWitness(
                layer=VerificationLayer.SMT,
                rule_name=f"{label}_unsat_core",
                explanation=(
                    f"Z3 proved constraint system '{label}' UNSATISFIABLE. "
                    f"Minimal UNSAT core: {list(core_ids)} -> {reasons}."
                ),
                conflicting_ids=core_ids,
                expected={"status": "sat"},
                observed={"status": "unsat", "minimal_unsat_core": core_details},
                evidence=core_evidence,
                repair_hint=repair_hint,
            )
            finding = VerificationFinding(
                layer=VerificationLayer.SMT,
                rule_name=f"{label}_unsat_core",
                passed=False,
                severity=VerificationSeverity.VIOLATION,
                summary=witness.explanation,
                details=witness.observed,
                evidence=core_evidence,
                counterexample=witness,
                repair_hint=repair_hint,
            )
            return SMTVerificationResult(
                status="unsat",
                minimal_unsat_core=core_ids,
                finding=finding,
            )

        finding = VerificationFinding(
            layer=VerificationLayer.SMT,
            rule_name=label,
            passed=False,
            severity=VerificationSeverity.WARNING,
            summary=(
                f"Z3 SMT solver returned 'unknown' for '{label}' (timeout={self._timeout_ms}ms)."
            ),
            details={"status": "unknown", "reason": str(solver.reason_unknown())},
        )
        return SMTVerificationResult(status="unknown", finding=finding)

    def verify_fact_store_policies(self, fact_store: FactStore) -> SMTVerificationResult:
        """Encode FactStore NumericFacts, accounting equations, and PolicyRules into Z3."""
        linear_constraints: list[LinearConstraint] = []
        grouped: dict[tuple[str, str], list[NumericFact]] = defaultdict(list)

        for fact in fact_store.numeric_facts:
            var_name = f"{fact.entity}::{fact.period}::{fact.metric.lower()}"
            linear_constraints.append(
                LinearConstraint(
                    constraint_id=f"fact:{fact.fact_id}",
                    terms=(LinearTerm(var=var_name, coeff=1.0),),
                    operator="==",
                    rhs=fact.value,
                    description=(
                        f"{fact.entity} ({fact.period}) {fact.metric} == {fact.value} {fact.unit}"
                    ),
                    evidence=fact.evidence,
                )
            )
            grouped[(fact.entity, fact.period)].append(fact)

        for (entity, period), facts in sorted(grouped.items()):
            metrics = {f.metric.lower() for f in facts}
            if {"revenue", "cogs", "gross_profit"}.issubset(metrics):
                linear_constraints.append(
                    LinearConstraint(
                        constraint_id=f"identity:gross_profit:{entity}:{period}",
                        terms=(
                            LinearTerm(var=f"{entity}::{period}::revenue", coeff=1.0),
                            LinearTerm(var=f"{entity}::{period}::cogs", coeff=-1.0),
                            LinearTerm(var=f"{entity}::{period}::gross_profit", coeff=-1.0),
                        ),
                        operator="==",
                        rhs=0.0,
                        description=(
                            f"Accounting identity: {entity} ({period}) "
                            "revenue - cogs - gross_profit == 0"
                        ),
                    )
                )
            if {"allocated_budget", "spent_budget", "remaining_budget"}.issubset(metrics):
                linear_constraints.append(
                    LinearConstraint(
                        constraint_id=f"identity:budget_balance:{entity}:{period}",
                        terms=(
                            LinearTerm(var=f"{entity}::{period}::allocated_budget", coeff=1.0),
                            LinearTerm(var=f"{entity}::{period}::spent_budget", coeff=-1.0),
                            LinearTerm(var=f"{entity}::{period}::remaining_budget", coeff=-1.0),
                        ),
                        operator="==",
                        rhs=0.0,
                        description=(
                            f"Budget identity: {entity} ({period}) "
                            "allocated - spent - remaining == 0"
                        ),
                    )
                )

        for rule in fact_store.policy_rules:
            matched_facts = fact_store.query_numeric(
                metric=rule.metric,
                entity=rule.entity_scope,
                period=rule.period_scope,
            )
            seen_scopes: set[tuple[str, str]] = set()
            for fact in matched_facts:
                scope = (fact.entity, fact.period)
                if scope in seen_scopes:
                    continue
                seen_scopes.add(scope)
                var_name = f"{fact.entity}::{fact.period}::{fact.metric.lower()}"
                op_literal = self._policy_op_to_literal(rule.operator)
                linear_constraints.append(
                    LinearConstraint(
                        constraint_id=f"policy:{rule.rule_id}:{fact.entity}:{fact.period}",
                        terms=(LinearTerm(var=var_name, coeff=1.0),),
                        operator=op_literal,
                        rhs=rule.threshold,
                        description=(
                            f"Policy '{rule.name}': {fact.entity} ({fact.period}) "
                            f"{rule.metric} {rule.operator.value} {rule.threshold}"
                        ),
                        evidence=rule.evidence,
                    )
                )

        return self.verify(
            linear_constraints=linear_constraints,
            label="smt_fact_store_consistency",
        )

    @staticmethod
    def _policy_op_to_literal(op: PolicyOperator) -> Literal["==", "<=", "<", ">=", ">"]:
        mapping: dict[PolicyOperator, Literal["==", "<=", "<", ">=", ">"]] = {
            PolicyOperator.EQ: "==",
            PolicyOperator.LE: "<=",
            PolicyOperator.LT: "<",
            PolicyOperator.GE: ">=",
            PolicyOperator.GT: ">",
        }
        return mapping[op]

    @staticmethod
    def _format_linear(lc: LinearConstraint) -> str:
        terms = " + ".join(f"{t.coeff}*{t.var}" for t in lc.terms)
        return f"{terms} {lc.operator} {lc.rhs}"

    @staticmethod
    def _build_comparison(lhs: Any, op: str, rhs: Any) -> Any:
        if op == "==":
            return lhs == rhs
        if op == "<=":
            return lhs <= rhs
        if op == "<":
            return lhs < rhs
        if op == ">=":
            return lhs >= rhs
        return lhs > rhs

    @staticmethod
    def _build_bool_expr(bc: BoolConstraint, get_bool: Any) -> Any:
        bvars = [get_bool(name) for name in bc.variables]
        if bc.kind == "assert_true":
            return bvars[0]
        if bc.kind == "assert_false":
            return z3.Not(bvars[0])
        if bc.kind == "implies":
            return z3.Implies(bvars[0], bvars[1])
        if bc.kind == "at_least_one":
            return z3.Or(*bvars)
        # mutually_exclusive: at most one variable can be True
        return z3.AtMost(*bvars, 1)

    @staticmethod
    def _z3_real_to_float(val: Any) -> float:
        if isinstance(val, z3.RatNumRef):
            return round(float(val.numerator_as_long()) / float(val.denominator_as_long()), 6)
        if isinstance(val, z3.AlgebraicNumRef):
            approx = val.approx(10)
            return round(float(approx.numerator_as_long()) / float(approx.denominator_as_long()), 6)
        return round(float(str(val)), 6)
