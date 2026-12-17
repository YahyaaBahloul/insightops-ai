# InsightOps AI — Symbolic Verification Engine ("Le Juge")

The Symbolic Verification Engine (`src/insightops/intelligence/symbolic/`) is the deterministic adjudication core of InsightOps AI. It executes **zero LLM calls** and acts as the final authority on numerical, temporal, relational, policy, and epistemic validity before any conclusion reaches the user.

---

## Why Deterministic Symbolic Verification?

### 1. Why Not Pure LLM-as-a-Judge?
Our empirical Apple M1 benchmark (`scripts/benchmark_models.py`) comparing `qwen3.5:4b` and `nanbeige/Nanbeige4.3-3B:q4_k_m` demonstrated the core limitation of neural-only judging:
- Even at 95% overall accuracy and 100% JSON schema adherence (`qwen3.5:4b`), **both local LLMs failed `en_regional_table` (`worst_margin_region`)**, miscomputing or misranking $\text{Gross Margin} = \text{Gross Profit} / \text{Revenue}$ across three rows.
- Asking a second LLM to "verify" the first LLM's arithmetic inherits correlated failure modes, consumes additional latency/RAM on a 16 GiB workstation, and still cannot produce formal counterexample proofs or minimal conflict sets.

### 2. Why Not JVM OWL/Description Logic Reasoners (HermiT / Pellet)?
- **Memory & Hardware Invariant Violation**: JVM-based OWL reasoners typically consume 1.5–4.0 GiB of heap and add heavy Java runtime complexity on an Apple M1 16 GiB workstation.
- **Open-World vs. Closed-World Mismatch**: Enterprise BI tables, ledgers, and regulatory decrees operate under **closed-world numerical and policy semantics** (accounting identities, budget conservation, Simpson's paradox mix-shift, exact statutory ceilings), which OWL/DL reasoners handle poorly.
- **Native Python + `arm64` Z3**: Pure Python (`AccountingVerifier`, `TemporalAndDatalogVerifier`, `EpistemicVerifier`) + `networkx` + native `arm64` `z3-solver` runs in-process in milliseconds with negligible RSS overhead and directly emits structured Pydantic `CounterexampleWitness` and `ContradictionWitness` payloads.

---

## Four-Layer Verification Architecture

```mermaid
flowchart TD
    LLM["Neural Agents (Translator & Proposer)"] --> FS["FactStore + Candidate Claims/Hypotheses"]
    FS --> L1["Layer 1: AccountingVerifier<br/>Identities, Variance Conservation, Simpson's Paradox"]
    FS --> L2["Layer 2: TemporalAndDatalogVerifier<br/>t_cause <= t_effect, Fixed-Point Datalog, NetworkX, Policy Rules"]
    FS --> L3["Layer 3: Z3ConstraintSolver<br/>Exact Rational Linear/Bool SMT + Minimal UNSAT Core"]
    FS --> L4["Layer 4: EpistemicVerifier<br/>EvidenceRef Grounding + Cross-Source Contradictions"]
    L1 --> ENG["SymbolicVerificationEngine ('Le Juge')"]
    L2 --> ENG
    L3 --> ENG
    L4 --> ENG
    ENG --> REP["VerificationReport<br/>(VERIFIED | REFUTED | CONTRADICTED | INSUFFICIENT_EVIDENCE)"]
    REP -->|CounterexampleWitness + Repair Hints| LLM
```

### Layer 1 — Accounting & Statistical Mix-Shift (`accounting.py`)
- **Compositional Accounting Identities**: Verifies `Gross Profit = Revenue - COGS`, `Gross Margin = Gross Profit / Revenue` (handling both ratio and percent units), `Operating Profit = Gross Profit - OpEx`, and `Remaining Budget = Allocated - Spent` within configurable tolerance $\epsilon$.
- **Segment Variance Conservation**: Verifies $|\Delta_{\text{total}} - \sum_i \Delta_i| \le \epsilon$, surfacing exact unexplained residuals.
- **Simpson's Paradox & Mix-Shift Decomposition**: Decomposes aggregate rate change $\Delta R = R_2 - R_1$ across segments into exact **rate effect**, **mix/volume effect**, and **interaction effect**:
  $$\Delta R = \sum_i w_{i,1}(r_{i,2}-r_{i,1}) + \sum_i (w_{i,2}-w_{i,1})r_{i,1} + \sum_i (w_{i,2}-w_{i,1})(r_{i,2}-r_{i,1})$$
  Explicitly flags Simpson's paradox whenever every segment moves in one direction while the aggregate moves in the opposite direction.

### Layer 2 — Temporal Precedence, Fixed-Point Datalog, NetworkX & Policy Rules (`datalog.py`)
- **Causal Temporal Precedence**: Enforces $t_{\text{cause}} \le t_{\text{effect}}$ on explicit `CausalLink`s and `FactStore` causal relations (`CAUSES`, `TRIGGERS`, `LEADS_TO`, `PRECEDES`), rejecting retroactive "causes" with exact inversion deltas.
- **Bottom-Up Fixed-Point Datalog**: Evaluates range-restricted Horn clauses (`head :- body_1, ..., body_k`) over a finite Herbrand universe with **guaranteed termination**, deriving transitive control/ownership, conflict-of-interest chains, and supply-chain impact closures with full base-fact provenance.
- **NetworkX Subgraph Projection**: Projects base + derived relations into an in-memory `networkx.DiGraph` for deterministic shortest/all-simple impact path tracing without needing a Neo4j daemon.
- **Policy Compliance Evaluator**: Evaluates grounded `PolicyRule` inequalities (`<=`, `<`, `>=`, `>`, `==`) against matching `NumericFact`s across commercial discount caps and public-sector subsidy ceilings.

### Layer 3 — Z3 SMT Constraint Solver & Minimal UNSAT Core (`smt.py`)
- Uses native `arm64` `z3-solver` with exact rational arithmetic (`Fraction` -> `z3.Q`) to eliminate floating-point artifacts.
- Tracks every linear/boolean assertion via `assert_and_track` with `:core.minimize = True`.
- When constraints are jointly unsatisfiable, extracts the **minimal UNSAT core** — the smallest subset of conflicting fact/rule IDs — and translates it into a `CounterexampleWitness` + repair hint so Milestone 5's LangGraph agent knows *exactly* which assumption to revise.

### Layer 4 — Epistemic Grounding & Contradiction Witnesses (`epistemic.py`)
- **Grounding Completeness**: Every `NumericFact`, `TemporalEvent`, `RelationalFact`, and `PolicyRule` in `FactStore` must carry at least one validated `EvidenceRef`. Any candidate `Claim` or `Hypothesis` lacking grounded `EvidenceRef`s is rejected (`UNGROUNDED_CLAIM` / `INSUFFICIENT_EVIDENCE`).
- **Cross-Source Contradiction Witnesses**: Detects numerical discrepancies and functional categorical conflicts across distinct sources (e.g., PostgreSQL ledger vs. extracted PDF dossier) and emits domain-valid `ContradictionWitness` objects.

---

## Worked Examples

### Example 1 — Commercial Gross Margin & Simpson's Paradox Audit
Suppose an LLM proposes: *"Enterprise gross margin dropped from 46.0% to 43.3% in Q3 because both Enterprise and SMB segments deteriorated."*

1. **Input Data (`SegmentPeriodPerformance`)**:
   - **Enterprise**: Q2 `30/50 = 60.0%` -> Q3 `18.6/30 = 62.0%` (**+2.0 pp**, weight fell `50% -> 25%`)
   - **SMB**: Q2 `16/50 = 32.0%` -> Q3 `33.3/90 = 37.0%` (**+5.0 pp**, weight surged `50% -> 75%`)
2. **Symbolic Execution (`AccountingVerifier.analyze_mix_shift`)**:
   - Aggregate rate moved `46.0% -> 43.25%` (`-2.75 pp`) **despite every segment improving**.
   - Exact decomposition: `rate_effect = +3.50 pp`, `mix_effect = -7.00 pp`, `interaction_effect = +0.75 pp` (sum = `-2.75 pp`).
3. **Verdict & Repair Hint**:
   - Flags `simpsons_paradox_detected = True` (`segments_improved_aggregate_declined`) and emits a `CounterexampleWitness` instructing the agent: *"Attribute the aggregate shift to segment volume mix-shift rather than within-segment performance deterioration."*

### Example 2 — France Travail-Style Public Subsidy Compliance & Contradiction Audit
Suppose a public-sector dossier requests an *Emploi Franc* hiring subsidy under Decree `2024-1290`:

1. **FactStore Inputs**:
   - `PolicyRule(rule_id="decree_2024_1290_aid_cap")`: `annual_aid_eur <= 5000.0` (cited to decree PDF span).
   - `NumericFact(fact_id="dossier_requested_aid")`: `annual_aid_eur = 6500.0` (cited to employer application PDF).
   - `RelationalFact(fact_id="pdf_contract_type")`: `(CONTRACT_TYPE, dossier:812345678, CDI)` from PDF dossier.
   - `RelationalFact(fact_id="sql_contract_type")`: `(CONTRACT_TYPE, dossier:812345678, CDD)` from DSN SQL registry.
2. **Symbolic Execution (`SymbolicVerificationEngine.verify`)**:
   - **Layer 2 (`PolicyRule`)**: Flags `policy_decree_2024_1290_aid_cap` violation (`6500.0 > 5000.0`, excess `+1500.0 EUR`).
   - **Layer 3 (`Z3ConstraintSolver`)**: Proves `UNSAT` with minimal core `["fact:dossier_requested_aid", "policy:decree_2024_1290_aid_cap:dossier:812345678:2026"]` (ignoring unrelated non-conflicting facts).
   - **Layer 4 (`EpistemicVerifier`)**: Emits a `ContradictionWitness` between `pdf_contract_type` (`CDI`) and `sql_contract_type` (`CDD`) citing both the PDF span and SQL row digest.
3. **Final Report**:
   - `overall_status = EpistemicStatus.CONTRADICTED`, with actionable `repair_hints` and exact `EvidenceRef`s for audit sign-off.
