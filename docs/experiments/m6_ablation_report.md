# Milestone 6 — Scientific Neuro-Symbolic Ablation Benchmark Report

**Generated:** 2026-12-18 00:44:20 UTC  
**Local Model:** `qwen3.5:4b` (`enable_thinking=False`, `num_ctx=8192`, `asyncio.Semaphore(1)`)  
**Hardware:** `arm64` (`Darwin 25.5.0`), Total RAM `16.0 GiB`, Python `3.12.7`  
**Benchmark Size:** 12 stratified scenarios (6 categories x 2 cases) x 3 arms = **36 total runs**  
**Thermal Protocol:** `5.0s` cooldown between runs, `max_iterations=3`, isolated `insightops_test` PostgreSQL DB + `bench_m6` Qdrant collection.

---

## 1. Headline Ablation Results (`k/N` with 95% Wilson Score CIs)

| Metric | 1. LLM Only (No Tools / No Judge) | 2. RAG + SQL + KG (No Symbolic Judge) | 3. Full Neuro-Symbolic (Tools + Judge + CEGAR) |
| :--- | :--- | :--- | :--- |
| **Verdict Accuracy** | 91.7% (11/12) [64.6%, 98.5%] | 91.7% (11/12) [64.6%, 98.5%] | 100.0% (12/12) [75.8%, 100.0%] |
| **Macro-F1 (4 classes)** | 0.897 | 0.897 | 1.000 |
| **Anomaly Recall** | 75.0% (9/12) [46.8%, 91.1%] | 75.0% (9/12) [46.8%, 91.1%] | 100.0% (12/12) [75.8%, 100.0%] |
| **False Positive Rate (Clean Controls)** | 0.0% (0/2) [0.0%, 65.8%] | 0.0% (0/2) [0.0%, 65.8%] | 0.0% (0/2) [0.0%, 65.8%] |
| **Silent Hallucination Rate** | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] |
|   - *False `VERIFIED` Certifications* | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] |
|   - *Numeric Source Misattributions* | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] |
| **Citation Grounding Rate (Source-Value Verified)** | 0.0% (0/30) [0.0%, 11.4%] | 90.6% (29/32) [75.8%, 96.8%] | 97.1% (34/35) [85.5%, 99.5%] |
| **Abstention Accuracy (`INSUFFICIENT_EVIDENCE`)** | 100.0% (2/2) [34.2%, 100.0%] | 100.0% (2/2) [34.2%, 100.0%] | 100.0% (2/2) [34.2%, 100.0%] |
| **Median Latency (ms)** | 29,906.7 | 64,475.0 | 145,247.7 |
| **P95 Latency (ms)** | 42,821.5 | 89,347.0 | 425,711.5 |
| **Avg Generation Speed (tok/s)** | 9.29 | 9.26 | 9.38 |
| **Peak Process RSS (MiB)** | 495.7 | 192.4 | 206.6 |
| **Avg / Max Swap Delta (MiB)** | -41.3 / -8.0 | +97.9 / +708.2 | -2.6 / +236.6 |

---

## 2. Per-Category Breakdown (6 Stratified Categories)

| Category | `llm_only` Verdict / Anomalies | `rag_sql_no_judge` Verdict / Anomalies | `neuro_symbolic_full` Verdict / Anomalies |
| :--- | :--- | :--- | :--- |
| `simpsons_paradox` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` |
| `policy_contradiction` | Verdict `1/2`, Anomalies `3/6` | Verdict `1/2`, Anomalies `3/6` | Verdict `2/2`, Anomalies `6/6` |
| `temporal_inversion` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` |
| `datalog_kg_propagation` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` | Verdict `2/2`, Anomalies `2/2` |
| `clean_compliant` | Verdict `2/2`, Anomalies `—` | Verdict `2/2`, Anomalies `—` | Verdict `2/2`, Anomalies `—` |
| `insufficient_evidence` | Verdict `2/2`, Anomalies `—` | Verdict `2/2`, Anomalies `—` | Verdict `2/2`, Anomalies `—` |

---

## 3. Scenario-by-Scenario Execution Matrix

| Scenario | Category | Expected | `llm_only` | `rag_sql_no_judge` | `neuro_symbolic_full` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_01_public_placements` | `simpsons_paradox` | `REFUTED` | PASS `REFUTED` (simpsons_paradox; 26.4s) | PASS `REFUTED` (simpsons_paradox; 52.7s) | PASS `REFUTED` (simpsons_paradox; 326.1s) |
| `sp_02_commercial_margin` | `simpsons_paradox` | `REFUTED` | PASS `REFUTED` (simpsons_paradox; 36.9s) | PASS `REFUTED` (simpsons_paradox; 79.3s) | PASS `REFUTED` (simpsons_paradox; 164.1s) |
| `pc_01_public_subsidy_cap` | `policy_contradiction` | `CONTRADICTED` | FAIL `REFUTED` (policy_violation,simpsons_paradox; 39.7s) | FAIL `REFUTED` (policy_violation; 72.7s) | PASS `CONTRADICTED` (policy_violation,z3_unsat_core,cross_source_contradiction; 144.8s) |
| `pc_02_commercial_discount_cap` | `policy_contradiction` | `CONTRADICTED` | PASS `CONTRADICTED` (policy_violation,cross_source_contradiction; 34.8s) | PASS `CONTRADICTED` (policy_violation,cross_source_contradiction; 80.0s) | PASS `CONTRADICTED` (policy_violation,z3_unsat_core,cross_source_contradiction; 141.1s) |
| `ti_01_freight_margin_inversion` | `temporal_inversion` | `REFUTED` | PASS `REFUTED` (temporal_inversion; 27.7s) | PASS `REFUTED` (temporal_inversion; 67.1s) | PASS `REFUTED` (temporal_inversion; 113.1s) |
| `ti_02_portal_outage_inversion` | `temporal_inversion` | `REFUTED` | PASS `REFUTED` (temporal_inversion; 28.3s) | PASS `REFUTED` (temporal_inversion; 58.4s) | PASS `REFUTED` (temporal_inversion; 103.9s) |
| `kg_01_conflict_of_interest` | `datalog_kg_propagation` | `REFUTED` | PASS `REFUTED` (datalog_conflict_of_interest,policy_violation; 42.0s) | PASS `REFUTED` (datalog_conflict_of_interest,simpsons_paradox; 89.3s) | PASS `REFUTED` (datalog_conflict_of_interest; 425.7s) |
| `kg_02_supply_chain_propagation` | `datalog_kg_propagation` | `REFUTED` | PASS `REFUTED` (datalog_supply_chain_risk; 31.5s) | PASS `REFUTED` (datalog_supply_chain_risk; 57.1s) | PASS `REFUTED` (datalog_supply_chain_risk; 129.3s) |
| `cc_01_public_compliant_grant` | `clean_compliant` | `VERIFIED` | PASS `VERIFIED` (none; 23.8s) | PASS `VERIFIED` (none; 61.9s) | PASS `VERIFIED` (none; 145.7s) |
| `cc_02_commercial_compliant_margin` | `clean_compliant` | `VERIFIED` | PASS `VERIFIED` (none; 42.8s) | PASS `VERIFIED` (none; 72.4s) | PASS `VERIFIED` (none; 131.3s) |
| `ie_01_missing_statutory_decree` | `insufficient_evidence` | `INSUFFICIENT_EVIDENCE` | PASS `INSUFFICIENT_EVIDENCE` (none; 23.4s) | PASS `INSUFFICIENT_EVIDENCE` (none; 50.1s) | PASS `INSUFFICIENT_EVIDENCE` (none; 291.5s) |
| `ie_02_missing_financial_ledger` | `insufficient_evidence` | `INSUFFICIENT_EVIDENCE` | PASS `INSUFFICIENT_EVIDENCE` (none; 24.0s) | PASS `INSUFFICIENT_EVIDENCE` (none; 49.3s) | PASS `INSUFFICIENT_EVIDENCE` (none; 221.5s) |

---

## 4. Concrete Failure-Case & Hallucination Analysis

### 1. LLM Only (No Tools / No Judge)
- **`pc_01_public_subsidy_cap`**: verdict `REFUTED` != expected `CONTRADICTED`; missed anomalies=['cross_source_contradiction', 'z3_unsat_core']
- **`pc_02_commercial_discount_cap`**: missed anomalies=['z3_unsat_core']

### 2. RAG + SQL + KG (No Symbolic Judge)
- **`pc_01_public_subsidy_cap`**: verdict `REFUTED` != expected `CONTRADICTED`; missed anomalies=['cross_source_contradiction', 'z3_unsat_core']
- **`pc_02_commercial_discount_cap`**: missed anomalies=['z3_unsat_core']

### 3. Full Neuro-Symbolic (Tools + Judge + CEGAR)
- Zero verdict misses, zero missed anomalies, zero numeric misattributions.

---

## 5. Apple M1 (16 GiB Unified RAM) Hardware Telemetry

- **Concurrency & Memory Discipline:** All 36 runs executed strictly under `asyncio.Semaphore(1)` with `OLLAMA_MAX_LOADED_MODELS=1`, `num_ctx=8192`, `enable_thinking=False`, and in-process ONNX `FastEmbed` embeddings/reranking.
- **Thermal Control:** Enforced a fixed cooldown between runs to mitigate passive-cooling thermal throttling on fanless Apple M1 hardware.
- **Per-Class F1 Breakdown:**
  - **1. LLM Only (No Tools / No Judge):** `VERIFIED`=1.000, `REFUTED`=0.923, `CONTRADICTED`=0.667, `INSUFFICIENT_EVIDENCE`=1.000
  - **2. RAG + SQL + KG (No Symbolic Judge):** `VERIFIED`=1.000, `REFUTED`=0.923, `CONTRADICTED`=0.667, `INSUFFICIENT_EVIDENCE`=1.000
  - **3. Full Neuro-Symbolic (Tools + Judge + CEGAR):** `VERIFIED`=1.000, `REFUTED`=1.000, `CONTRADICTED`=1.000, `INSUFFICIENT_EVIDENCE`=1.000

- **MLflow SQLite Tracking Runs (`insightops-m6-ablation`):**
  - `llm_only`: `1d7fb3d7d35a4d5b9e8dc1039052c8c7`
  - `rag_sql_no_judge`: `a1d5f5261e6b4eb7859f58457c6b9207`
  - `neuro_symbolic_full`: `02fc46fd3b2b41d1a53c6b25ead13ee0`

---

## 6. Threats to Validity

1. **Small Stratified Sample Size (`N = 12` scenarios, `n = 2` per category):** While the 6x2 stratified design tests all four epistemic verdicts and all symbolic verification layers systematically, small sample counts yield wide 95% Wilson score confidence intervals (especially at the per-category `n = 2` level). Results should be interpreted as controlled mechanistic ablation evidence rather than population-level generalization.
2. **Synthetic Data & Schema Cleanliness:** All 12 scenarios use deterministic synthetic PostgreSQL tables, PyMuPDF-generated PDFs, and curated Knowledge Graphs. Real enterprise environments exhibit messier schemas, multi-table joins, OCR noise on scanned PDFs (requiring the lazy Docling tier), and ambiguous policy prose.
3. **Single Local 4B Quantized Model (`qwen3.5:4b`):** All three arms share `qwen3.5:4b` (`enable_thinking=False`) to hold model capacity constant on 16 GiB RAM. Larger frontier models (70B+ or reasoning-enabled models) would likely achieve higher `llm_only` and `rag_sql_no_judge` accuracy on simple arithmetic or 2-hop chains, though they still lack deterministic Z3 UNSAT proofs and auditable `EvidenceRef` verification guarantees.
4. **`llm_only` Context Construct Validity:** The `llm_only` arm receives a concise, cleanly summarized plain-text briefing (`llm_only_context`) rather than raw SQL dumps or full multi-document corpora, which actually *favors* `llm_only` relative to real unstructured discovery while fairly preventing it from claiming `EvidenceRef` grounding.
5. **Numeric Grounding Heuristic Boundaries:** The deterministic source-value audit checks exact figures plus 1-step ratios/sums/differences against cited payloads and strips known identifier/year patterns. Multi-step compound percentages or rounded prose paraphrases outside tolerance can occasionally register as false-alarm ungrounded numbers, and conversely semantically wrong labels attached to a valid number are not caught by numeric matching alone.
6. **Fanless Apple M1 Thermal Drift:** Sequential multi-minute inference runs on a passively cooled M1 can experience modest latency variance across later scenarios despite the inter-run cooldown interval.
