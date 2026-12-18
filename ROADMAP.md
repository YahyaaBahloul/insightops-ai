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

## [x] Milestone 6 — Synthetic Enterprise Benchmark, Ablations & M1 Telemetry

**Deliverables:**
- Deterministic 12-scenario stratified benchmark suite (`evaluation/scenarios.py`, `evaluation/seeder.py`) covering 6 categories × 2 cases across public-sector and enterprise BI domains, isolated strictly to `insightops_test` PostgreSQL DB and `bench_m6` Qdrant collection.
- Three controlled ablation arms (`evaluation/arms.py`) on identical local `qwen3.5:4b`: `llm_only`, `rag_sql_no_judge` (SQL + Hybrid Qdrant + KG, Symbolic Judge disabled), and `neuro_symbolic_full` (full `InvestigationOrchestrator` + Symbolic Judge + CEGAR).
- Rigorous evaluation metrics (`evaluation/metrics.py`: 95% Wilson score CIs, 4-class Macro-F1, anomaly recall, FPR, silent hallucination rate, deterministic source-value citation grounding, abstention accuracy, M1 latency/RSS/swap telemetry), resumable JSONL runner + SQLite MLflow tracking (`scripts/run_ablation_benchmark.py`), and scientific report (`docs/experiments/m6_ablation_report.md`).

**Acceptance Criteria:**
- [x] Full 12-scenario × 3-arm (36 live `qwen3.5:4b` runs) ablation suite runs reproducibly with JSONL checkpointing and MLflow tracking, outputting exact `k/N` + 95% Wilson CIs and M1 hardware telemetry.
- [x] Neuro-symbolic configuration achieves `100.0% (12/12)` verdict accuracy (`Macro-F1=1.000`), `100.0% (12/12)` anomaly recall, `0/2` FPR, and `97.1% (34/35)` (`100%` non-abstention) citation grounding versus `91.7% (11/12)` accuracy and `75.0% (9/12)` anomaly recall on both neural-only baselines.

---

## [x] Milestone 7 — Next.js Investigation Workspace UI

**Deliverables:**
- Backend workspace support endpoints (`src/insightops/api/v1/`): CORS middleware configured via `Settings`, paginated audit history (`GET /api/v1/investigations`), and structured M6 ablation benchmark API (`GET /api/v1/benchmarks/ablation` backed by `docs/experiments/m6_ablation_summary.json`).
- Next.js App Router + strict TypeScript + Tailwind CSS Audit & Investigation Workspace (`frontend/`): investigation launcher with `max_iterations` control, live elapsed timer, and preset prompts; persisted audit history sidebar; verdict & adjudicated claims header; Symbolic Judge Proof Panel ("Le Juge": side-by-side Cross-Source Contradiction cards, Z3 Minimal UNSAT Core cards, Simpson's Paradox mix-shift horizontal bars, Datalog/KG SVG node-link graph, deduplicated policy/temporal findings); chronological Neuro-Symbolic Trace Timeline with CEGAR feedback; accessible clickable `EvidenceRef` slide-over provenance drawer; live System Health Bar; and Scientific Benchmark (M6) comparison tab.

**Acceptance Criteria:**
- [x] Users can launch investigations, instantly inspect persisted PostgreSQL audit trails, drill into Symbolic Judge proofs and clickable SHA-256 `EvidenceRef` spans/row digests, and review live M6 3-arm ablation metrics.
- [x] `npm run lint`, `npm run typecheck`, `npm run build`, backend test suite (`>= 90%` coverage), and live Chrome visual/a11y verification pass with zero errors.

---

## [x] Milestone 8 — On-Premise Production Packaging, Hardening & Release Polish

**Deliverables:**
- Multi-stage non-root production Dockerfiles (`infrastructure/docker/backend.Dockerfile` on Debian Trixie `python:3.12-slim-trixie` for native `arm64`/`amd64` Z3 wheel support with zero dev/PyTorch bloat, and `infrastructure/docker/frontend.Dockerfile` on `node:22-alpine` with Next.js `standalone` output) plus root and `frontend/.dockerignore`.
- On-premise production Compose stack (`docker-compose.prod.yml`) with internal-only Postgres & Qdrant networking, explicit memory ceilings, health-gated startup, `no-new-privileges:true`, and configurable `INSIGHTOPS_OLLAMA_BASE_URL` for host Ollama or GPU vLLM/Ollama servers (preserving `docker-compose.yml` strictly for native M1 dev).
- CI completeness (`.github/workflows/ci.yml` `frontend-quality` job running `npm ci`, `lint`, `typecheck`, and `build` + strict `mypy` across `src tests evaluation`).
- Enterprise release documentation: RGPD / EU AI Act on-premise hardening checklist (`docs/deployment/on-premise-hardening.md` covering PostgreSQL RLS multi-region isolation, TLS proxy, `sqlglot` + `insightops_ro` defense-in-depth, and M1-to-GPU scaling) and finalized root `README.md` with measured Milestone 6 ablation results and full quickstarts.

**Acceptance Criteria:**
- [x] `docker compose -f docker-compose.prod.yml config`, `backend.Dockerfile`, and `frontend.Dockerfile` build cleanly as non-root (`uid=10001`) with verified runtime imports and zero PyTorch/dev bloat.
- [x] All backend (`ruff`, `mypy --strict`, `pytest >= 90%` coverage) and frontend (`lint`, `typecheck`, `build`) quality gates pass cleanly and release documentation is ready for `v1.0.0`.
