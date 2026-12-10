# AGENTS.md — InsightOps AI Engineering & Architectural Invariants

This file is the authoritative engineering contract for all coding agents (`CLAUDE.md` and `.agent.md` symlink here) working on **InsightOps AI**.

---

## 1. Project Identity

**InsightOps AI** is a local-first, neuro-symbolic, multi-agent enterprise business investigation and BI reasoning platform. It answers complex business questions by combining controlled SQL/Python analytics, hybrid document retrieval, knowledge graph traversal, and deterministic symbolic verification—producing evidence-backed, auditable conclusions without ever fabricating data, calculations, or citations.

---

## 2. Hardware & Memory Invariants (Apple M1, 16 GiB Unified RAM, Passive Cooling)

- **Native `arm64` Execution Everywhere**:
  - Pin Python `3.12` (`arm64`) via `uv` and `.python-version`.
  - Never run FastAPI, ML models, embeddings, or document parsers inside Docker on macOS during local development (Linux containers in Docker Desktop lack Apple Metal/MPS GPU acceleration and waste guest RAM).
- **Strict Docker Scope**:
  - Docker Compose is reserved strictly for stateful data infrastructure (`postgres:16` capped at `512m`, `qdrant` capped at `768m`) under a `3.0 GB` Docker Desktop VM ceiling.
  - Defer Neo4j; represent the Knowledge Graph in PostgreSQL node/edge tables projected into in-memory `NetworkX` graphs.
- **Controlled Local LLM Inference**:
  - Enforce `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `num_ctx=8192`, `keep_alive=5m`, and an async `asyncio.Semaphore(1)` in `ModelProvider`.
  - Never load multiple large LLMs concurrently on 16 GiB RAM.
- **Zero Model Ping-Pong**:
  - Keep embeddings (`BAAI/bge-small-en-v1.5`) and reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) in-process in Python rather than serving them via Ollama, avoiding costly LLM eviction/reload cycles.
- **Two-Tier Document Parsing**:
  - Keep heavy layout parsing (`Docling`) behind a lazy `DocumentParser` interface.
  - Default to lightweight native extractors (`PyMuPDF` / `pdfplumber` / `python-docx`).
  - Explicitly flush Ollama (`keep_alive=0`) before invoking `Docling` on complex/scanned PDFs.

---

## 3. Neuro-Symbolic Division of Labor

- **Neural Role (Translator & Proposer)**:
  - LLMs perform semantic interpretation, task decomposition, candidate SQL drafting, entity/relation extraction, and hypothesis formulation.
  - The LLM is **never** the final authority on numerical, temporal, or logical validity.
- **Symbolic Role (Deterministic Verifier)**:
  - All financial/accounting identities (`Gross Profit = Revenue - COGS`, `Gross Margin = Gross Profit / Revenue`), segment variance conservation, Simpson's paradox mix-shift checks, temporal precedence (`t_cause <= t_effect`), Datalog policy/relational rules, contradiction witnesses, and `EvidenceRef` provenance checks must execute deterministically in `src/insightops/intelligence/symbolic/`.
- **Deterministic SQL & Tool Execution**:
  - Every LLM-proposed SQL query must pass `sqlglot` AST validation (`SELECT` / `WITH` only; reject multi-statement queries, DDL, and DML) and execute via a read-only PostgreSQL role (`default_transaction_read_only = on`, `statement_timeout = '5s'`).
  - Never execute unrestricted LLM-generated Python code.

---

## 4. Codebase & Quality Standards

- **Modular-Monolith Layout**:
  - All application code lives under `src/insightops/` with strict unidirectional package boundaries and zero circular imports.
  - Never create empty placeholder directories or stub modules ahead of the milestone that implements them.
- **Typed Contracts & Secrets**:
  - Use Pydantic v2 models (`frozen=True` where immutable) for all configs, API schemas, domain entities, and tool inputs/outputs.
  - Wrap sensitive credentials and tokens in `SecretStr`; never log secrets or commit `.env` files, raw data, or model weights.
- **Observability**:
  - Emit structured logs via `structlog` + `contextvars` with `request_id` correlation across async boundaries.
  - Monitor Apple Silicon RAM and swap pressure via `insightops.core.system`.
- **Definition of Done (Every Milestone)**:
  All four checks must pass with exit code `0`:
  1. `uv run ruff check .`
  2. `uv run ruff format --check .`
  3. `uv run mypy --strict src tests`
  4. `uv run pytest --cov=insightops --cov-report=term-missing` (`>= 90%` coverage)

---

## 5. Git & Collaboration Discipline

- Never run `git commit`, `git push`, `git reset --hard`, or rewrite Git history without explicit user approval.
- Never claim a feature or check passes without running the actual verification commands after the final edit.
- Document significant architectural trade-offs as numbered ADRs under `docs/decisions/`.
