# On-Premise Production Hardening & Governance Guide

This guide outlines the security, sovereignty, RGPD, and EU AI Act controls for deploying **InsightOps AI** inside an enterprise or public-sector on-premise environment (e.g., regional public agencies, financial audit teams, regulated operations) using [`docker-compose.prod.yml`](../../docker-compose.prod.yml).

---

## 1. Data Sovereignty & Air-Gapped Execution

- **Zero External LLM Egress:** All neural planning and extraction execute exclusively against a private local/on-premise inference server configured via `INSIGHTOPS_OLLAMA_BASE_URL` (host Ollama or an internal GPU server).
- **Zero External Runtime Assets or Telemetry:**
  - Frontend uses native system geometric sans/monospace font stacks (no runtime `fonts.googleapis.com` requests) and ships with `NEXT_TELEMETRY_DISABLED=1`.
  - Embeddings (`BAAI/bge-small-en-v1.5`, `Qdrant/bm25`) and cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) run in-process via ONNX Runtime (`fastembed`), stored on a persistent mounted volume (`/app/.cache/fastembed`) so air-gapped hosts can pre-seed weights once and disconnect from the internet.
- **No PyTorch Runtime Bloat:** Production images omit PyTorch and optional `docling` OCR dependencies by default (`uv sync --frozen --no-dev`), keeping container attack surface and RAM minimal.

---

## 2. Database Security & Multi-Region Isolation (PostgreSQL RLS)

### Dual-Role Privilege Separation
- **Write Role (`insightops`):** Used exclusively for Alembic schema migrations, ingestion lineage writes, and persisting `investigations` / `audit_logs`.
- **Analytics Read-Only Role (`insightops_ro`):** Configured in [`infrastructure/postgres/init.sql`](../../infrastructure/postgres/init.sql) with:
  - `default_transaction_read_only = on`
  - `statement_timeout = '5s'`
  - `SELECT`-only grants on `public` tables (zero `INSERT`, `UPDATE`, `DELETE`, or `DDL` privileges).
- **Secret Rotation:** Never keep default development passwords (`insightops_dev`, `insightops_ro_dev`, `change_me_in_production`). Inject strong random credentials via Vault, Kubernetes Secrets, or Docker Secrets, and alter `insightops_ro` password immediately after database initialization.

### Multi-Region Row-Level Security (RLS)
When multiple regional directorates (for example, France Travail regional teams such as `IDF` and `HDF`) share one PostgreSQL cluster, enforce strict tenant/region boundaries inside PostgreSQL itself—never rely on LLM prompt instructions for access control:

```sql
-- Example RLS policy on regional performance / subsidy tables
ALTER TABLE regional_subsidy_dossiers ENABLE ROW LEVEL SECURITY;
ALTER TABLE regional_subsidy_dossiers FORCE ROW LEVEL SECURITY;

CREATE POLICY regional_team_isolation
ON regional_subsidy_dossiers
FOR SELECT
TO insightops_ro
USING (region_code = current_setting('app.region_code', true));
```

In the API layer, set the authenticated caller's claim inside the read-only transaction before executing `SafeSQLTool` (`SET LOCAL app.region_code = :verified_jwt_region`), and pass the matching `region_code` payload filter to Qdrant's `HybridRetriever`. Even if an LLM generates a broad `SELECT *`, PostgreSQL and Qdrant physically return only rows/chunks authorized for that region.

---

## 3. Defense-in-Depth Against Prompt Injection & Unsafe SQL

Every LLM-proposed database query passes through **three independent barriers**:

1. **AST Validation (`sqlglot`, Postgres dialect):** Single-statement `SELECT` or `WITH` queries only; multi-statement queries, DDL/DML (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `COPY`, `GRANT`, `CREATE`), and unsafe admin functions are rejected before touching a DB socket.
2. **Database Role & Row Cap:** Executed exclusively via `insightops_ro` (`default_transaction_read_only = on`, `statement_timeout = '5s'`) with a strict `max_rows` cap.
3. **No Arbitrary Code Execution:** The platform never executes LLM-generated Python code. All mathematical, accounting, mix-shift, temporal, Datalog, and Z3 SMT verifications run inside audited, static Python modules under `src/insightops/intelligence/symbolic/`.

---

## 4. Container, Network & TLS Hardening

| Control | Production Implementation |
|---|---|
| **Non-Root Containers** | `backend` runs as `insightops` (`uid/gid 10001`, `nologin`); `frontend` runs as `nextjs` (`uid/gid 10001`). Both enforce `security_opt: ["no-new-privileges:true"]`. |
| **Network Segmentation** | `postgres` and `qdrant` sit strictly on `insightops_internal` with **zero host port bindings**. `backend` (`127.0.0.1:8000`) and `frontend` (`127.0.0.1:3000`) bind to loopback only. |
| **TLS 1.3 & Reverse Proxy** | Terminate TLS 1.3 at Nginx, Caddy, or Traefik on the host; enforce HSTS, request size limits, and forward authenticated identity headers (OIDC / Keycloak / ProConnect) before routing to `127.0.0.1:3000` and `127.0.0.1:8000`. |
| **CORS & Qdrant Auth** | Lock `INSIGHTOPS_CORS_ALLOWED_ORIGINS` strictly to the production HTTPS origin (e.g., `["https://audit.internal.example"]`) and set a non-empty `INSIGHTOPS_QDRANT_API_KEY`. |
| **Memory Ceilings** | Explicit per-service limits in `docker-compose.prod.yml` (`postgres: 768m`, `qdrant: 1g`, `backend: 1536m`, `frontend: 512m` = `3.8 GiB` total excluding LLM server). |
| **Structured Audit Logging** | `INSIGHTOPS_LOG_FORMAT=json` with `X-Request-ID` correlation across async boundaries for direct ingestion into SIEM / Loki / ELK stacks. |

---

## 5. RGPD & EU AI Act Alignment

- **Human Oversight & Traceability (EU AI Act Art. 14):** Every investigation persists its full chronological Detective → Safe Tools → Symbolic Judge → CEGAR trace in PostgreSQL (`investigations` + `audit_logs`). Every verdict links directly to SHA-256 `EvidenceRef` locators (`row_digest`, `query_hash`, PDF `page_number` and `[char_start:char_end]`).
- **Epistemic Abstention:** When required records or regulatory decrees are absent, the Epistemic Coverage Gate refuses to certify `VERIFIED` and emits `INSUFFICIENT_EVIDENCE` rather than guessing.
- **Data Minimization & Right to Erasure (RGPD Art. 5 & 17):**
  - Pseudonymize direct personal identifiers (NIR, emails, phone numbers) prior to ingestion when not strictly needed for entity governance checks.
  - Because every vector chunk in Qdrant carries `document_id` payload metadata linked to `source_documents`, erasure of a retired dossier deletes the PostgreSQL lineage row and Qdrant points by `document_id` filter cleanly.

---

## 6. On-Premise GPU Scaling Guide (Dev M1 → Production Inference)

The Symbolic Judge (`Z3`, `Datalog`, `NetworkX`, `Accounting`, `Epistemic`) adds `<50 ms` of deterministic CPU overhead per verification pass and ~`40 MiB` RSS. End-to-end latency is dominated almost entirely by local token generation speed:

| Deployment Tier | Hardware & Runtime | Model Profile | Expected Speed | Typical 3-Iter Audit Latency | Recommended Config |
|---|---|---|---|---|---|
| **Local Workstation (Measured)** | Apple M1 (16 GiB RAM, passive cooling) + Ollama | `qwen3.5:4b` (Q4) | **~9.3 tok/s** *(measured)* | **~145 s** median *(measured M6)* | `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `Semaphore(1)` |
| **Departmental On-Premise** | 1× NVIDIA L4 (24 GB VRAM) or A10G (24 GB VRAM) + Ollama / vLLM | 4B–8B (FP16 / AWQ) | **~140–200 tok/s** *(estimated)* | **~7–12 s** | Point `INSIGHTOPS_OLLAMA_BASE_URL` to GPU server; increase `Semaphore` concurrency per GPU KV-cache budget |
| **Enterprise Multi-Team** | 1× NVIDIA L40S (48 GB) or A100 (80 GB) + vLLM continuous batching | 14B–32B (AWQ / FP8) | **~120–250 tok/s** *(estimated)* | **~6–10 s** | Swap `ModelProvider` adapter to vLLM OpenAI-compatible structured JSON endpoint (zero changes to Orchestrator or Symbolic Judge) |

---

## 7. Pre-Production Deployment Checklist

- [ ] Replace all default PostgreSQL (`insightops` and `insightops_ro`), Qdrant, and API credentials via secrets manager.
- [ ] Run database migrations: `docker compose -f docker-compose.prod.yml exec backend alembic upgrade head`.
- [ ] Verify `/api/v1/health/ready` returns `status: "ready"` (`postgres: true`, `qdrant: true`, `config: true`).
- [ ] Configure TLS 1.3 reverse proxy + SSO authentication in front of `127.0.0.1:3000` and `127.0.0.1:8000`.
- [ ] Set `INSIGHTOPS_CORS_ALLOWED_ORIGINS` and `NEXT_PUBLIC_API_BASE_URL` to the production HTTPS domain.
- [ ] Enable PostgreSQL RLS policies on sensitive multi-region tables and verify cross-region isolation with a staging test.
- [ ] Configure automated encrypted PostgreSQL backups (`pg_dump`) and Qdrant snapshot retention.
