# InsightOps AI

A local-first, neuro-symbolic, multi-agent business investigation platform engineered for Apple Silicon (M1, 16 GiB unified memory).

InsightOps AI answers complex enterprise questions (e.g., *"Why did gross profit decline during the last 90 days?"*) by pairing LLM semantic reasoning with deterministic SQL/DuckDB analytics, hybrid document retrieval, knowledge graph traversal, and formal symbolic verification—never inventing numbers, sources, or causal relationships.

---

## Architecture Overview

```mermaid
flowchart TB
    API["FastAPI Layer (src/insightops/api/)"] --> ORCH["LangGraph Orchestrator (Milestone 5)"]
    ORCH --> AGENTS["Specialist Agents (SQL, Docs, KG, Hypothesis, Critic, Synthesis)"]
    AGENTS --> SYM["Symbolic Verifier (Datalog, Accounting Identities, Temporal Rules)"]
    AGENTS --> MPROV["ModelProvider (Ollama Metal / Optional Remote)"]
    AGENTS --> INFRA["PostgreSQL 16 + Qdrant (Docker Compose, Capped) + DuckDB"]
```

### Core Engineering Principles
- **Apple M1 16 GiB Budget**: FastAPI, embeddings (`bge-small-en-v1.5`), reranking, DuckDB, and symbolic reasoning run natively on macOS `arm64`. Docker is restricted strictly to PostgreSQL 16 and Qdrant (`<= 1.3 GiB` container limits).
- **Neuro-Symbolic Separation**: LLMs propose queries, relations, and hypotheses; deterministic symbolic checks verify arithmetic conservation, Simpson's paradox mix-shifts, temporal precedence, Datalog policy rules, and `EvidenceRef` citations.
- **Modular-Monolith Layout**: All code lives under `src/insightops/` with strict unidirectional boundaries (only `core` and `api` exist in Milestone 1—no empty placeholder packages).

---

## Current Repository Structure (Milestone 1)

```text
insightops-ai/
├── AGENTS.md                 # Engineering & M1 hardware invariants (CLAUDE.md, .agent.md symlink here)
├── ROADMAP.md                # Incremental Milestones 0-8 with acceptance criteria
├── pyproject.toml            # uv project metadata, ruff, mypy --strict, pytest config
├── .python-version           # Pinned Python 3.12 (arm64)
├── .github/workflows/ci.yml  # Automated lint, typecheck, and coverage CI
├── docs/decisions/           # Architecture Decision Records (ADRs 0001-0003)
├── src/insightops/
│   ├── main.py               # FastAPI factory, lifespan, RequestContextMiddleware
│   ├── core/                 # Settings, structlog + contextvars, errors, M1 RAM/swap diagnostics
│   └── api/v1/               # /health/live, /health/ready, /system/diagnostics
└── tests/
    ├── unit/                 # Config, logging, and system diagnostics tests
    └── integration/          # FastAPI async endpoint, readiness, and error envelope tests
```

---

## Local Development & Verification

### 1. Sync Native `arm64` Python 3.12 Environment
```bash
uv sync
```

### 2. Run Quality Gates
```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src tests
uv run pytest --cov=insightops --cov-report=term-missing
```

### 3. Start Local API Server
```bash
uv run uvicorn insightops.main:create_app --factory --reload --host 127.0.0.1 --port 8000
```

Available Milestone 1 endpoints:
- `GET /api/v1/health/live` — Liveness probe
- `GET /api/v1/health/ready` — Extensible readiness registry probe
- `GET /api/v1/system/diagnostics` — Live Apple Silicon `arm64` RAM, swap, and process RSS telemetry

---

## Documentation
- [AGENTS.md](AGENTS.md) — Architectural & hardware rules
- [ROADMAP.md](ROADMAP.md) — Full project roadmap
- [docs/decisions/](docs/decisions/) — Architecture Decision Records (`0001`–`0003`)
