# InsightOps AI — Neuro-Symbolic Enterprise & Public-Sector Audit Platform

[![CI](https://github.com/YahyaaBahloul/insightops-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/YahyaaBahloul/insightops-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Next.js 15](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)
![Coverage 90.7%](https://img.shields.io/badge/Coverage-90.7%25-2ea44f)

> **Local-first, sovereign, neuro-symbolic multi-agent BI & compliance reasoning platform ("Le Détective / Le Juge").**  
> Combines local open-weights LLM exploration with deterministic formal verification (**Z3 SMT minimal UNSAT cores**, **fixed-point Datalog + NetworkX**, **Simpson's Paradox mix-shift decomposition**, and **cryptographic `EvidenceRef` provenance**)—built and benchmarked end-to-end under a strict **16 GiB Apple M1** memory ceiling.

*Version française exécutive disponible ici : [`docs/PRESENTATION_FR.md`](docs/PRESENTATION_FR.md)*

![InsightOps AI Audit Workspace — Persisted France Travail CONTRADICTED investigation showing Verdict Header and Symbolic Judge proof cards (Cross-Source Contradiction, Z3 Minimal UNSAT Core, Simpson's Paradox Mix-Shift, and Datalog Knowledge Graph)](docs/assets/workspace-audit.png)

---

## 1. Architecture: "Le Détective & Le Juge"

LLMs excel at semantic interpretation, SQL drafting, and cross-document search—but remain unreliable on arithmetic, strict policy ceilings, temporal ordering, and statistical paradoxes. **InsightOps AI** enforces a strict separation of duties:

```mermaid
flowchart LR
    Q["Audit Question"] --> D["Le Détective (Neural Layer)<br/>Local LLM (qwen3.5:4b, Semaphore=1)"]
    D --> T1["SafeSQLTool<br/>sqlglot AST + insightops_ro"]
    D --> T2["DocumentSearchTool<br/>Qdrant Dense+BM25 RRF + Cross-Encoder"]
    D --> T3["KnowledgeGraphTool<br/>PostgreSQL + NetworkX"]
    T1 & T2 & T3 --> FS["Typed FactStore<br/>Every fact bound to SHA-256 EvidenceRef"]
    FS --> J["Le Juge (Symbolic Engine — 0 LLM Calls)<br/>Accounting & Simpson's Mix-Shift · Temporal · Datalog · Z3 UNSAT Core · Epistemic"]
    J -- "Counterexample / Repair Hint (CEGAR loop)" --> D
    J -- "VERIFIED / REFUTED / CONTRADICTED / INSUFFICIENT_EVIDENCE" --> R["Auditable InvestigationReport<br/>Persisted in PostgreSQL + Next.js Workspace"]
```

| Layer | Role | Concrete Stack |
|---|---|---|
| **Le Détective (Neural Proposer)** | Translates business/audit questions into guarded tool calls and structured facts. **Never** has final authority on numerical or logical validity. | Provider-agnostic `ModelProvider` (`qwen3.5:4b` via Ollama, grammar-constrained JSON, `asyncio.Semaphore(1)`), `sqlglot` AST guard, Qdrant hybrid retrieval (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25` + `ms-marco-MiniLM-L-6-v2` via ONNX `fastembed`), NetworkX KG. |
| **Le Juge (Deterministic Verifier)** | Executes **0 LLM calls**. Proves or refutes claims deterministically and produces machine-checkable counterexamples. | Pure-Python Accounting & Simpson's Paradox decomposition (`rate_effect` vs `mix_effect`), temporal precedence (`t_cause <= t_effect`), bottom-up fixed-point Datalog + NetworkX conflict/impact chains, native `arm64` **Z3 SMT** minimal UNSAT cores, cross-source epistemic contradiction detector. |
| **Bounded CEGAR Loop & Epistemic Gate** | Feeds exact Z3/tool counterexamples back for bounded self-correction (`max_iterations=3`) and refuses to certify `VERIFIED` when evidence is incomplete (`INSUFFICIENT_EVIDENCE`). | LangGraph `StateGraph`, deterministic tool-call fingerprinting, PostgreSQL audit persistence (`investigations` + `audit_logs`), FastAPI REST API, Next.js 15 Audit Workspace. |

---

## 2. Empirical Results: Controlled 3-Arm Ablation Benchmark (Milestone 6)

We evaluated **3 controlled architectures** running the exact same local **`qwen3.5:4b`** model (`enable_thinking=False`, `num_ctx=8192`) across **12 stratified audit scenarios** (6 categories × 2 cases across public-sector subsidy/governance and enterprise finance = **36 live local runs**, tracked in SQLite MLflow and isolated to `insightops_test`).

| Metric (with 95% Wilson Score CIs) | 1. `llm_only` | 2. `rag_sql_no_judge` | 3. `neuro_symbolic_full` |
|---|---:|---:|---:|
| **Verdict Accuracy** | 91.7% (11/12) [64.6%, 98.5%] | 91.7% (11/12) [64.6%, 98.5%] | **100.0% (12/12) [75.8%, 100.0%]** |
| **Macro-F1 (4 classes)** | 0.897 | 0.897 | **1.000** |
| **Anomaly Recall** | 75.0% (9/12) [46.8%, 91.1%] | 75.0% (9/12) [46.8%, 91.1%] | **100.0% (12/12) [75.8%, 100.0%]** |
| **False Positive Rate (Clean Controls)** | 0.0% (0/2) [0.0%, 65.8%] | 0.0% (0/2) [0.0%, 65.8%] | **0.0% (0/2) [0.0%, 65.8%]** |
| **Silent Hallucination Rate (False `VERIFIED` / Ungrounded Numbers)** | 0.0% (0/12) [0.0%, 24.2%] | 0.0% (0/12) [0.0%, 24.2%] | **0.0% (0/12) [0.0%, 24.2%]** |
| **Citation Grounding (Source-Value Verified)** | 0.0% (0/30) [0.0%, 11.4%] | 90.6% (29/32) [75.8%, 96.8%] | **97.1% (34/35) [85.5%, 99.5%]** *(100% on 10 non-abstention scenarios: 30/30)* |
| **Abstention Accuracy (`INSUFFICIENT_EVIDENCE`)** | 100.0% (2/2) [34.2%, 100.0%] | 100.0% (2/2) [34.2%, 100.0%] | **100.0% (2/2) [34.2%, 100.0%]** |
| **Spurious Hallucinated Anomalies** | 2 (`simpsons_paradox` on `pc_01`, `policy_violation` on `kg_01`) | 1 (`simpsons_paradox` on `kg_01`) | **0** |
| **Median / P95 Latency (Apple M1 16 GiB)** | 29.9s / 42.8s | 64.5s / 89.3s | 145.2s / 425.7s |
| **Avg Token Speed / Peak RSS** | 9.29 tok/s · 495.7 MiB | 9.26 tok/s · 192.4 MiB | 9.38 tok/s · 206.6 MiB |

### Concrete Neural-Only Failure Modes Eliminated by "Le Juge"
Although the quantitative *Silent Hallucination Rate* above tracks false `VERIFIED` certifications and ungrounded numeric misattributions (`0/12` across all three arms), neural-only baselines still produced severe qualitative reasoning errors when attaching accurate source figures to inverted prose—errors that deterministic verification eliminates by construction:
- **Inverted arithmetic sign (`sp_02_commercial_margin`):** Cited claim stated *"Enterprise channel margin dropped from 60.0% (Q2) to 62.0% (Q3), while SMB channel margin dropped from 32.0% (Q2) to 37.0% (Q3)"*.
- **Self-contradictory temporal proof (`ti_01_freight_margin_inversion`):** Emitted *"Temporal precedence is satisfied (`t_cause <= t_effect`)"* inside a report whose verdict was `REFUTED` for temporal inversion.
- **Zero formal proofs & phantom anomalies:** Neither baseline can produce a Z3 minimal UNSAT core (`9/12` anomaly recall vs `12/12`), and both hallucinated phantom anomaly flags on unrelated audits (`llm_only`: `simpsons_paradox` on `pc_01` and `policy_violation` on `kg_01`; `rag_sql_no_judge`: `simpsons_paradox` on `kg_01`).

### Honest Limitations & Threats to Validity
1. **Latency cost on consumer Apple M1 (16 GiB, passive cooling):** Multi-step Detective + Judge + Synthesis runs at `~2.25×` the latency of `rag_sql_no_judge` (`145.2s` median at `9.38 tok/s`). Moving inference to a single on-premise NVIDIA L4/A10G (`~140+ tok/s`) brings the same workflow under ~10–15 seconds without changing any symbolic code (see [`docs/deployment/on-premise-hardening.md`](docs/deployment/on-premise-hardening.md)).
2. **Sample size (`N = 12`, `n = 2` per category):** 95% Wilson CIs overlap (`[75.8%, 100.0%]` vs `[64.6%, 98.5%]`); this benchmark provides controlled mechanistic validation rather than large-scale statistical significance.
3. **Clean synthetic corpora:** Real-world scanned PDFs require enabling the optional lazy `Docling` deep-OCR tier (`uv sync --extra deep-ocr`) with explicit Ollama VRAM flush (`keep_alive=0`).

### Prototype vs. Production Readiness (`v1.0.0`)
`v1.0.0` is a **validated engineering prototype and reference architecture**—end-to-end tested and benchmarked for local single-workstation execution, not a drop-in turnkey production appliance. Before operating in a multi-team regulated enterprise or public-sector environment, complete the production hardening prerequisites documented in [`docs/deployment/on-premise-hardening.md`](docs/deployment/on-premise-hardening.md):
- **Authentication & Federation (AuthN / OIDC):** Terminate TLS 1.3 and enforce OIDC / Keycloak / ProConnect SSO at the reverse proxy and API boundary.
- **PostgreSQL Row-Level Security (RLS):** Enable multi-region/tenant RLS policies on analytics tables (`SET LOCAL app.region_code` inside read-only transactions) paired with matching Qdrant payload filters.
- **Async Job Queue & SSE Streaming:** Move long-running multi-iteration investigations off synchronous HTTP requests onto a durable background worker queue with Server-Sent Events (SSE) progress updates.
- **On-Premise GPU / vLLM Scaling:** Point `ModelProvider` to a dedicated internal GPU inference server (Ollama or vLLM with continuous batching) to cut multi-iteration latency from `~145s` on M1 to `<15s` without touching the Symbolic Judge.

Full report: [`docs/experiments/m6_ablation_report.md`](docs/experiments/m6_ablation_report.md).

---

## 3. Quickstart

### Prerequisites (Local Apple Silicon / macOS Dev)
- Python `3.12` (`arm64`) + [`uv`](https://docs.astral.sh/uv/)
- Node.js `22+` (for the Next.js workspace)
- Docker Desktop (used **only** for `postgres:16` + `qdrant` during native macOS dev)
- [Ollama](https://ollama.com/) with `ollama pull qwen3.5:4b` (for live local LLM runs)

### A. Native M1 Local Development
```bash
# 1. Start PostgreSQL (512m) & Qdrant (768m)
docker compose up -d

# 2. Install Python 3.12 arm64 environment & apply Alembic migrations
uv sync
uv run alembic upgrade head

# 3. Start Ollama with strict M1 single-model memory invariants
./scripts/start_ollama_m1.sh

# 4. Terminal 1 — Start FastAPI API natively on arm64
uv run uvicorn insightops.main:create_app --factory --host 127.0.0.1 --port 8000

# 5. Terminal 2 — Start Next.js Audit Workspace
cd frontend && npm ci && npm run dev
```
Open **`http://localhost:3000`** to access the **Audit Workspace** (persisted PostgreSQL audit history, Symbolic Judge Proof Panel, clickable SHA-256 `EvidenceRef` provenance drawer, live system telemetry bar) and the **Scientific Benchmark (M6)** tab.

### B. End-to-End 3-Anomaly Demo (France Travail Subsidy & Mix-Shift Audit)
```bash
# Instant deterministic mock run (zero LLM wait, real Postgres + Qdrant + Symbolic Judge)
uv run python scripts/run_demo_investigation.py --mock

# Live local qwen3.5:4b run (seeds Postgres + PDF decree + KG, runs full Detective -> Judge -> CEGAR loop)
uv run python scripts/run_demo_investigation.py
```

### C. Reproduce Milestone 6 Ablation Benchmark
```bash
# Instant dry-run validation
uv run python scripts/run_ablation_benchmark.py --mock

# Full 12-scenario x 3-arm (36 runs) live benchmark with resumable JSONL checkpoint & MLflow logging
uv run python scripts/run_ablation_benchmark.py --model qwen3.5:4b --cooldown-seconds 5 --resume
```

### D. On-Premise Production Deployment (Linux / Docker)
> *Note: Keep `docker-compose.yml` for native macOS M1 development. Use `docker-compose.prod.yml` for containerized Linux/on-premise deployments.*

```bash
# Build & launch non-root production stack (postgres, qdrant, backend, frontend)
docker compose -f docker-compose.prod.yml up -d --build

# Run database migrations inside the backend container
docker compose -f docker-compose.prod.yml exec backend alembic upgrade head
```
Configure `INSIGHTOPS_OLLAMA_BASE_URL` to point to host Ollama (`http://host.docker.internal:11434`) or an internal GPU inference server. See [`docs/deployment/on-premise-hardening.md`](docs/deployment/on-premise-hardening.md) for TLS, PostgreSQL RLS multi-region isolation, secret rotation, and GPU sizing.

---

## 4. Quality Gates

Every milestone enforces strict static analysis, typing, and test coverage (`>= 90%`):

```bash
# Backend static checks, strict mypy, and unit+integration test suite
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src tests evaluation
uv run pytest -m "not ollama" --cov=insightops --cov-report=term-missing

# Frontend lint, strict TypeScript, and standalone production build
cd frontend && npm run lint && npm run typecheck && npm run build
```

---

## 5. Architecture & Documentation Index

- **Executive Overview (FR):** [`docs/PRESENTATION_FR.md`](docs/PRESENTATION_FR.md)
- **Symbolic Verification Engine Specification:** [`docs/architecture/symbolic-engine.md`](docs/architecture/symbolic-engine.md)
- **Milestone 6 Scientific Ablation Report:** [`docs/experiments/m6_ablation_report.md`](docs/experiments/m6_ablation_report.md)
- **On-Premise Hardening, RGPD & EU AI Act Checklist:** [`docs/deployment/on-premise-hardening.md`](docs/deployment/on-premise-hardening.md)
- **Milestone Delivery Roadmap:** [`ROADMAP.md`](ROADMAP.md)
- **Architecture Decision Records (ADRs):**
  - [`0001 — Modular-Monolith src/ Layout`](docs/decisions/0001-modular-monolith-src-layout.md)
  - [`0002 — Apple Silicon M1 16 GiB Memory Budget & Empirical Telemetry`](docs/decisions/0002-apple-silicon-memory-budget.md)
  - [`0003 — Neuro-Symbolic Verification Division of Labor`](docs/decisions/0003-neuro-symbolic-verification.md)
