# ADR 0002: Apple Silicon M1 (16 GiB Unified Memory) Resource Budget

- **Status**: Accepted
- **Date**: 2026-12-10
- **Milestone**: Milestone 1

## 1. What We Decided
Execute the Python backend, DuckDB, in-process embeddings (`BAAI/bge-small-en-v1.5`), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), and symbolic engine natively on macOS `arm64`, while restricting Docker Compose (in Milestone 2) strictly to PostgreSQL 16 (`512m` limit) and Qdrant (`768m` limit) inside a `3.0 GB` Docker Desktop VM ceiling. Local Ollama inference is constrained to one loaded quantized model (`Q4_K_M`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `num_ctx=8192`) guarded by `asyncio.Semaphore(1)`. Neo4j is deferred in favor of PostgreSQL KG tables + `NetworkX`.

## 2. Why It Is Necessary
Empirical baseline inspection of the target M1 MacBook Air (`16.00 GiB` unified RAM) showed macOS and developer tools already compressing `6.44 GiB` and holding `8.60 GiB` of swap before any AI stack started. Loading an 8B model (~5 GiB), a heavy Docker VM (8 GiB default), Neo4j's JVM (2 GiB), and Docling concurrently would immediately thrash SSD swap and thermally throttle the fanless M1 chassis.

## 3. How It Works Internally
- **Native Metal access**: Ollama runs natively on macOS to access Apple Metal GPU bandwidth; Python runs natively `arm64` to avoid Linux VM translation overhead.
- **No Ollama model ping-pong**: Keeping compact embeddings (~130 MB) and reranking (~90 MB) in-process prevents Ollama from unloading/reloading the 5 GiB LLM on every RAG retrieval step.
- **Two-tier document parsing**: Fast path (`PyMuPDF`/`pdfplumber`/`python-docx`) handles born-digital docs in `<50 MB` RAM; heavy `Docling` layout parsing runs lazily only after flushing Ollama (`keep_alive=0`).
- **Built-in telemetry**: `insightops.core.system` monitors `arm64` execution, process RSS, available memory, and swap pressure from Milestone 1 onward.

## 4. Alternatives Considered
1. **Full Docker Compose dev stack (FastAPI + ML inside Linux containers)**: Rejected because Docker Desktop on macOS cannot expose Metal/MPS to Linux containers and duplicates OS memory overhead.
2. **Serving embeddings via Ollama + running Neo4j**: Rejected due to multi-second model reload latency and unnecessary ~2 GiB JVM memory overhead.

## 5. Why We Selected This Solution
It keeps total InsightOps active RAM footprint within ~6.5–7.5 GiB during active agent investigations, leaving headroom for macOS/IDE responsiveness while keeping all components behind clean interfaces (`ModelProvider`, `DocumentParser`) for remote or cloud scaling.

## 6. How We Verify It Works
- `GET /api/v1/system/diagnostics` reports `is_native_arm64 = true`, process RSS, and live swap pressure status.
- Unit tests verify deterministic pressure classification (`healthy`, `low_memory`, `elevated_swap`, `critical`).
- Milestone 2 and Milestone 6 benchmarks enforce container limits and record peak RSS/swap under load.

## 7. Empirical M1 Measurements (Milestones 3 & 4)
- **In-Process ONNX Hybrid Retrieval (`fastembed`, `arm64`, zero PyTorch)**:
  - Baseline Python process RSS: `49.44 MiB` -> steady-state after loading `BAAI/bge-small-en-v1.5` (dense) + `Qdrant/bm25` (sparse) + `Xenova/ms-marco-MiniLM-L-6-v2` (cross-encoder reranker) and running inference: `448.17 MiB` (`+398.73 MiB` total delta; `+304.36 MiB` models-only).
- **Symbolic Verification Engine (`networkx` + native `arm64` `z3-solver==4.16.0.0`)**:
  - Verified `libz3.4.16.dylib` executes natively as `Mach-O 64-bit arm64`.
  - Baseline Python process RSS: `49.75 MiB` -> after importing symbolic engine: `67.67 MiB` (`+17.92 MiB`) -> after full 4-layer verification including Z3 minimal UNSAT core extraction: `90.20 MiB` (**`+40.45 MiB`** total overhead vs. 1.5–4.0 GiB for JVM OWL reasoners).
- **Local Ollama Model Benchmark (`scripts/benchmark_models.py`, 5 FR/EN structured cases, `num_ctx=8192`)**:
  - `--no-thinking` mode: **`qwen3.5:4b`** outperformed `nanbeige/Nanbeige4.3-3B:q4_k_m` decisively (**95% accuracy**, **100% JSON adherence**, **0 retries**, **9.0 tok/s**, **+514 MiB swap**) vs. Nanbeige (**74% accuracy**, **4.7 tok/s**, **+1618 MiB swap**). Both models failed `en_regional_table` (`worst_margin_region`), empirically validating the mandatory deterministic symbolic verification layer ("Le Juge").
  - `--thinking` mode: Unconstrained thinking hit the `120s` `ReadTimeout` on 9/10 cases; default remains `qwen3.5:4b` with `ollama_enable_thinking=False` and optional `ollama_num_predict` token cap for bounded thinking experiments.
