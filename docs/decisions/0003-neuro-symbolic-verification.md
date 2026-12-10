# ADR 0003: Neuro-Symbolic Verification Division of Labor

- **Status**: Accepted
- **Date**: 2026-12-10
- **Milestone**: Milestone 1

## 1. What We Decided
Enforce a strict architectural separation between **neural reasoning** (LLMs as semantic translators and hypothesis proposers) and **symbolic verification** (deterministic Python rule, algebraic, temporal, and provenance adjudication). The LLM is never the final authority on numerical accuracy, causal consistency, or logical validity.

## 2. Why It Is Necessary
Small-to-medium quantized local models (3B–8B `Q4_K_M`) excel at language parsing and structured extraction but exhibit correlated reasoning failures when acting as their own critic—routinely overlooking arithmetic discrepancies, Simpson's paradox mix-shifts, temporal inversions, and unsupported numerical claims.

## 3. How It Works Internally
- **Neural component**: Translates natural-language questions into investigation plans, drafts read-only SQL queries, extracts candidate relations with span offsets, and proposes typed `Hypothesis` and `Claim` objects.
- **SQL guardrail**: Every LLM-proposed SQL query must pass `sqlglot` AST validation (`SELECT`/`WITH` only; multi-statement, DDL, and DML rejected) and run under a read-only Postgres role (`statement_timeout = '5s'`).
- **Symbolic engine (`intelligence/symbolic/`, Milestone 4)**: Deterministically verifies:
  1. Accounting & compositional identities (`Gross Profit = Revenue - COGS`, segment variance conservation).
  2. Simpson's paradox mix-shift diagnostics.
  3. Temporal precedence (`t_cause <= t_effect`) and Datalog relational/policy rules over the Knowledge Graph.
  4. Epistemic provenance (`EvidenceRef` verification) and explicit `ContradictionWitness` emission when sources conflict.

## 4. Alternatives Considered
1. **Pure LLM-as-a-Judge / ReAct loop**: Rejected because neural self-critique cannot guarantee arithmetic conservation or formal constraint satisfaction.
2. **JVM-based OWL/RDF reasoners (HermiT/Pellet)**: Rejected due to ~2 GiB JVM memory overhead and weak support for numerical accounting invariants.

## 5. Why We Selected This Solution
A pure-Python symbolic engine (augmented optionally with `z3-solver` UNSAT cores in Milestone 4) runs in `<30 MB` RAM, executes deterministically in milliseconds, produces human-auditable counterexample witnesses for LangGraph self-correction, and enables rigorous Milestone 6 ablation experiments.

## 6. How We Verify It Works
- Milestone 4 unit tests verify planted arithmetic errors, temporal inversions, Simpson's paradox cases, and ungrounded claims are deterministically rejected with explicit counterexamples.
- Milestone 5 integration tests confirm `sqlglot` rejects unsafe SQL before database execution.
- Milestone 6 ablation benchmarks measure unsupported-claim and constraint-violation reductions against neural-only baselines.
