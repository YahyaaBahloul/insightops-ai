# ADR 0001: Modular-Monolith `src/insightops/` Package Layout

- **Status**: Accepted
- **Date**: 2026-12-10
- **Milestone**: Milestone 1

## 1. What We Decided
Organize all Python backend, ingestion, intelligence, agentic, and orchestration modules inside a single installable `src/insightops/` package (`core`, `api`, and in later milestones `domain`, `persistence`, `ingestion`, `intelligence`, `agents`, `orchestration`) managed by `uv` and `hatchling`. Directories are created only in the milestone that implements them—no empty placeholder packages.

## 2. Why It Is Necessary
Splitting a single-host local-first platform across disconnected top-level packages (`backend/`, `ingestion/`, `intelligence/`) forces brittle `PYTHONPATH` manipulation, complicates Docker/CI packaging, and encourages inconsistent configuration and logging setups across subsystems.

## 3. How It Works Internally
- `pyproject.toml` declares `packages = ["src/insightops"]` under `[tool.hatch.build.targets.wheel]` and `mypy_path = "src"`.
- `uv sync` installs `insightops-ai` in editable mode into `.venv/`, so `uvicorn`, `pytest`, `mypy`, and scripts resolve `import insightops.*` identically without path hacks.
- Strict unidirectional layering is enforced by convention and `mypy --strict`: `api` -> `orchestration`/`agents` -> `intelligence`/`ingestion`/`persistence` -> `domain` -> `core`.

## 4. Alternatives Considered
1. **Multiple top-level packages (`backend/`, `ingestion/`, `intelligence/`)**: Rejected due to `PYTHONPATH` friction and duplicated dependency/config wiring.
2. **Microservices from Day 1**: Rejected because separate FastAPI processes waste scarce 16 GiB RAM, add IPC serialization overhead, and complicate local debugging without yielding any Milestone 1–6 benefit.

## 5. Why We Selected This Solution
A modular monolith delivers clean domain boundaries and testability while preserving single-process memory efficiency on an M1 MacBook Air and allowing straightforward service extraction later if SaaS scale demands it.

## 6. How We Verify It Works
- `uv sync` installs the editable wheel cleanly.
- `uv run mypy --strict src tests` and `uv run pytest` resolve all `insightops.*` imports with zero `PYTHONPATH` overrides.
- Repository tree inspection confirms zero empty placeholder directories exist.
