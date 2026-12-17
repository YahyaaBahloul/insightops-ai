# InsightOps AI — Engineering Roadmap

Incremental, milestone-driven build plan optimized for an Apple M1 (16 GiB unified memory) development workstation. Every milestone requires passing `ruff`, `mypy --strict`, and `pytest` (`>= 90%` coverage) before advancing.

---

## [x] Milestone 0 — Hardware/Repo Audit & Architectural Blueprint

**Deliverables:**
- Repository and Git baseline inspection (`main`, clean working tree, remote verified).
- Apple M1 hardware, memory/swap telemetry, and native `arm64` toolchain audit (`uv`, Homebrew, Docker Desktop, Node.js).
- Target neuro-symbolic architecture, component/data-flow/agent workflow diagrams, and M1 16 GiB feasibility rules.

**Acceptance Criteria:**
- [x] Verified native `arm64` toolchain and quantified baseline memory/swap constraints.
- [x] Approved `src/insightops/` modular-monolith layout, Python `3.12` target, Docker VM bounds, and Milestone 1 scope.

---

## [x] Milestone 1 — Backend Foundation & Architecture Baseline

**Deliverables:**
- Governance files (`AGENTS.md`, `CLAUDE.md`, `.agent.md`, `ROADMAP.md`).
- Repository hygiene (`.python-version`, `.gitignore`, `.env.example`, `README.md`, `pyproject.toml`).
- Architecture Decision Records (`docs/decisions/0001`–`0003`).
- `src/insightops/core/` (`config.py`, `logging.py`, `system.py`, `errors.py`).
- `src/insightops/api/v1/health.py` (`/health/live`, `/health/ready`, `/system/diagnostics`) and `src/insightops/main.py`.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) and unit/integration test suite.

**Acceptance Criteria:**
- [x] `uv sync` resolves native `arm64` Python 3.12 environment cleanly.
- [x] `uv run ruff check .`, `uv run ruff format --check .`, and `uv run mypy --strict src tests` exit `0`.
- [x] `uv run pytest --cov=insightops --cov-report=term-missing` passes 100% of tests with `>= 90%` coverage.
- [x] Health and diagnostics endpoints report live `arm64` memory/swap metrics and propagate `X-Request-ID`.

---

## [x] Milestone 2 — Infrastructure, Persistence & Canonical Domain Models

**Deliverables:**
- `docker-compose.yml` running only `postgres:16` (`512m` limit) and `qdrant` (`768m` limit) with persistent volumes and health checks.
- Read-only PostgreSQL analytics role (`statement_timeout = '5s'`).
- Canonical domain models (`src/insightops/domain/`): `Entity`, `EvidenceRef`, `Claim`, `Hypothesis`, `ContradictionWitness`.
- Async SQLAlchemy engine, Alembic migrations, KG node/edge schema, and entity alias registry (`src/insightops/persistence/`).
- Live Postgres/Qdrant readiness probes wired into `/api/v1/health/ready`.

**Acceptance Criteria:**
- [x] `docker compose up -d` brings up healthy Postgres and Qdrant containers within `<= 1.3 GiB` total container memory.
- [x] Alembic migrations upgrade/downgrade cleanly from scratch.
- [x] Read-only DB role rejects `INSERT`/`UPDATE`/`DDL` and cancels queries exceeding `5s`.
- [x] All quality gates and integration tests pass with `>= 90%` coverage.

---

## [x] Milestone 3 — Data Ingestion & Hybrid Retrieval Pipeline

**Deliverables:**
- Structured ingestion (`CSV`, `XLSX`, `Parquet`) with DuckDB profiling, schema discovery, and lineage tracking (`src/insightops/ingestion/`).
- Two-tier unstructured parser (`PyMuPDF`/`pdfplumber`/`python-docx` default + lazy `Docling` behind `DocumentParser` protocol).
- In-process dense + sparse embedding (`BAAI/bge-small-en-v1.5`) and cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- Qdrant hybrid indexing with RRF fusion and page/character-span `EvidenceRef` citations.

**Acceptance Criteria:**
- [x] End-to-end ingestion of sample CSV/XLSX/PDF/DOCX files preserves full provenance and idempotent re-indexing.
- [x] Hybrid search returns ranked chunks with valid `EvidenceRef` page/span metadata without invoking Ollama.
- [x] Peak RSS during standard ingestion stays within M1 memory budget without swap spikes.

---

## [x] Milestone 4 — ModelProvider Abstraction & Symbolic Verification Engine

**Deliverables:**
- Provider-agnostic `ModelProvider` protocol (`src/insightops/intelligence/llm/`) with `OllamaModelProvider` (`OLLAMA_MAX_LOADED_MODELS=1`, `num_ctx=8192`, `asyncio.Semaphore(1)`, native `think` toggle, optional `num_predict` cap, and `flush_model` Docling hook).
- Local quantized model benchmark (`scripts/benchmark_models.py` + MLflow SQLite `BenchmarkTracker`) comparing `qwen3.5:4b` vs `nanbeige/Nanbeige4.3-3B:q4_k_m` on FR/EN structured extraction & reasoning tasks.
- Pure-Python + native `arm64` Z3 Symbolic Verification Engine (`src/insightops/intelligence/symbolic/`): accounting identities, segment variance conservation, Simpson's paradox mix-shift decomposition, temporal precedence, bottom-up fixed-point Datalog + NetworkX, policy rules, Z3 minimal UNSAT core extraction, and epistemic grounding/contradiction witnesses.

**Acceptance Criteria:**
- [x] `ModelProvider` reliably produces schema-valid Pydantic outputs under `Semaphore(1)` concurrency control.
- [x] Symbolic engine deterministically catches planted arithmetic errors, temporal inversions, Simpson's paradox reversals, and missing `EvidenceRef` citations with explicit counterexample witnesses.

---

## [x] Milestone 5 — Specialist Agent Tools & Bounded LangGraph Orchestration

**Deliverables:**
- Typed specialist tools (`src/insightops/agents/tools/`): `sqlglot`-guarded read-only SQL runner (`SafeSQLTool`, `SELECT`/`WITH` only, `insightops_ro`, live schema/value catalog, single-period baseline gap detection), hybrid document retriever (`DocumentSearchTool`), NetworkX/Datalog KG traversal (`KnowledgeGraphTool` with live entity catalog), and deterministic tool-call fingerprinting (`ToolRegistry`).
- Bounded neuro-symbolic LangGraph state machine (`src/insightops/orchestration/`) with typed `DetectiveToolPlan`, Epistemic Coverage Gate, deterministic SQL mix-shift inference, cross-modality contradiction detection, `max_iterations` self-correction loop, and PostgreSQL audit persistence (`InvestigationRepository`).
- Investigation REST API (`POST /api/v1/investigations`, `GET /api/v1/investigations/{investigation_id}`) and realistic France Travail-style live + mock end-to-end demo (`scripts/run_demo_investigation.py`).

**Acceptance Criteria:**
- [x] Multi-step investigations execute end-to-end against real Postgres + Qdrant + Ollama (`qwen3.5:4b`) without exceeding iteration or memory budgets.
- [x] Malicious or malformed SQL proposed by an LLM is blocked by `sqlglot` before touching PostgreSQL.
- [x] Refuted hypotheses trigger bounded re-investigation or emit explicit `ContradictionWitness` / `CounterexampleWitness` / `INSUFFICIENT_EVIDENCE` outputs with deduplicated `EvidenceRef` provenance.

---

## [ ] Milestone 6 — Synthetic Enterprise Benchmark, Ablations & M1 Telemetry

**Deliverables:**
- Deterministic synthetic enterprise dataset generator (`evaluation/`) with ground-truth root causes, planted inconsistencies, missing evidence, and contradictory documents.
- Automated ablation harness comparing: (1) Plain LLM, (2) RAG-only, (3) Single agent with tools, (4) Multi-agent without symbolic verifier, and (5) Full Neuro-Symbolic multi-agent system.
- Reproducible experiment logs and M1 latency/RAM/swap benchmark report (`docs/experiments/`).

**Acceptance Criteria:**
- [ ] Full ablation suite runs reproducibly from saved configs and outputs SQL accuracy, Recall@K, citation accuracy, unsupported-claim rate, symbolic violation rate, and latency/memory metrics.
- [ ] Neuro-symbolic configuration demonstrates measurable reduction in unsupported-claim and constraint-violation rates over neural-only baselines.

---

## [ ] Milestone 7 — Next.js Investigation Workspace UI

**Deliverables:**
- Next.js workspace (`frontend/`) with investigation runner, live SSE step traces, data source status manager, interactive causal Knowledge Graph view, contradiction witness alerts, and clickable `EvidenceRef` citation drawers.

**Acceptance Criteria:**
- [ ] Users can upload local datasets, launch investigations, inspect every agent step and symbolic proof trace, and verify citations directly against source rows/document spans.

---

## [ ] Milestone 8 — Production Packaging, Hardening & Release Documentation

**Deliverables:**
- `docker-compose.prod.yml` for Linux/cloud deployment, security hardening, OpenTelemetry tracing, and finalized technical documentation + demo walkthrough.

**Acceptance Criteria:**
- [ ] Full stack builds and passes smoke tests in containerized production mode.
- [ ] Complete architecture, benchmark, and onboarding documentation is ready for technical review.
