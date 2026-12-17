"""Typed tool catalog and deterministic SHA-256 tool-call fingerprinting."""

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from insightops.agents.tools.kg_tool import KnowledgeGraphTool
from insightops.agents.tools.retrieval_tool import DocumentSearchTool
from insightops.agents.tools.sql_tool import SafeSQLTool, TableSchemaInfo
from insightops.core.errors import InsightOpsError
from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.retrieval import RetrievalFilter

ToolName = Literal["sql_query", "document_search", "kg_traverse"]


def compute_tool_fingerprint(tool_name: str, args: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 fingerprint of `tool_name` + canonical sorted JSON args."""
    canonical = json.dumps(
        {"tool": tool_name.strip().lower(), "args": dict(args)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


class ToolCallRequest(BaseModel):
    """Typed tool invocation emitted by the neural detective planner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: ToolName
    args: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionRecord(BaseModel):
    """Auditable record of one tool invocation (or blocked duplicate call)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: ToolName
    args: dict[str, Any] = Field(default_factory=dict)
    fingerprint: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    skipped_duplicate: bool = False
    success: bool = True
    summary: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: tuple[EvidenceRef, ...] = ()
    error: str | None = None


class ToolRegistry:
    """Typed registry dispatching safe SQL, document retrieval, and KG tools with deduplication."""

    def __init__(
        self,
        *,
        sql_tool: SafeSQLTool | None = None,
        retrieval_tool: DocumentSearchTool | None = None,
        kg_tool: KnowledgeGraphTool | None = None,
    ) -> None:
        self._sql_tool = sql_tool
        self._retrieval_tool = retrieval_tool
        self._kg_tool = kg_tool

    def available_tool_names(self) -> tuple[ToolName, ...]:
        """Return tuple of configured tool modalities in this registry."""
        names: list[ToolName] = []
        if self._sql_tool is not None:
            names.append("sql_query")
        if self._retrieval_tool is not None:
            names.append("document_search")
        if self._kg_tool is not None:
            names.append("kg_traverse")
        return tuple(names)

    async def get_sql_schema_tables(self) -> tuple[TableSchemaInfo, ...]:
        """Return typed live PostgreSQL TableSchemaInfo entries when SQL tool is configured."""
        if self._sql_tool is None:
            return ()
        getter = getattr(self._sql_tool, "get_schema_catalog", None)
        if not callable(getter):
            return ()
        try:
            tables = await self._sql_tool.get_schema_catalog()
        except Exception:
            return ()
        return tuple(tables)

    async def get_sql_schema_summary(self) -> str:
        """Return compact live PostgreSQL schema catalog for the SQL planner prompt."""
        if self._sql_tool is None:
            return "No SQL tool configured."
        tables = await self.get_sql_schema_tables()
        if not tables:
            return "No domain analytics tables found in public schema."
        return "\n".join(f"- {table.format_compact()}" for table in tables)

    async def get_kg_catalog_summary(self) -> str:
        """Return compact live Knowledge Graph entity list for the KG planner prompt."""
        if self._kg_tool is None:
            return "No KG tool configured."
        getter = getattr(self._kg_tool, "get_entity_catalog", None)
        if not callable(getter):
            return "KG entity catalog unavailable."
        try:
            entities = await self._kg_tool.get_entity_catalog()
        except Exception as exc:
            return f"KG entity catalog lookup failed: {exc}"
        if not entities:
            return "No Knowledge Graph entities found."
        return ", ".join(f"{label} ({ntype})" for label, ntype in entities)

    def describe_tools(self) -> list[dict[str, str]]:
        """Return structured metadata of available tools for planner prompt injection."""
        catalog: list[dict[str, str]] = []
        if self._sql_tool is not None:
            catalog.append(
                {
                    "tool_name": self._sql_tool.name,
                    "description": self._sql_tool.description,
                    "args_schema": '{"sql": "SELECT ...", "max_rows": 100}',
                }
            )
        if self._retrieval_tool is not None:
            catalog.append(
                {
                    "tool_name": self._retrieval_tool.name,
                    "description": self._retrieval_tool.description,
                    "args_schema": '{"query": "...", "top_k": 5}',
                }
            )
        if self._kg_tool is not None:
            catalog.append(
                {
                    "tool_name": self._kg_tool.name,
                    "description": self._kg_tool.description,
                    "args_schema": (
                        '{"entity_query": "...", "target_query": null, "check_conflicts": true}'
                    ),
                }
            )
        return catalog

    async def execute(
        self,
        request: ToolCallRequest,
        *,
        seen_fingerprints: set[str],
    ) -> ToolExecutionRecord:
        """Execute a tool call if unseen, or block and record a duplicate fingerprint hit."""
        fingerprint = compute_tool_fingerprint(request.tool_name, request.args)
        if fingerprint in seen_fingerprints:
            return ToolExecutionRecord(
                tool_name=request.tool_name,
                args=dict(request.args),
                fingerprint=fingerprint,
                skipped_duplicate=True,
                success=False,
                summary=f"Skipped duplicate {request.tool_name} call ({fingerprint[:12]}).",
                error="duplicate_tool_call_blocked",
            )

        seen_fingerprints.add(fingerprint)
        try:
            if request.tool_name == "sql_query":
                if self._sql_tool is None:
                    raise InsightOpsError("SafeSQLTool is not configured in ToolRegistry.")
                sql_str = str(request.args.get("sql", ""))
                max_rows_raw = request.args.get("max_rows")
                max_rows = int(max_rows_raw) if max_rows_raw is not None else None
                res = await self._sql_tool.execute(sql_str, max_rows=max_rows)
                return ToolExecutionRecord(
                    tool_name="sql_query",
                    args=dict(request.args),
                    fingerprint=fingerprint,
                    success=True,
                    summary=f"SQL returned {res.row_count} row(s) ({res.evidence_ref.source_id}).",
                    payload=res.model_dump(mode="json"),
                    evidence_refs=(res.evidence_ref,),
                )

            if request.tool_name == "document_search":
                if self._retrieval_tool is None:
                    raise InsightOpsError("DocumentSearchTool is not configured in ToolRegistry.")
                query = str(request.args.get("query", ""))
                top_k = int(request.args.get("top_k", 5))
                raw_filters = request.args.get("filters")
                filters = (
                    RetrievalFilter.model_validate(raw_filters)
                    if isinstance(raw_filters, dict)
                    else None
                )
                doc_res = await self._retrieval_tool.search(
                    query,
                    top_k=top_k,
                    filters=filters,
                    rerank=bool(request.args.get("rerank", True)),
                )
                return ToolExecutionRecord(
                    tool_name="document_search",
                    args=dict(request.args),
                    fingerprint=fingerprint,
                    success=True,
                    summary=f"Document search returned {len(doc_res.hits)} chunk(s).",
                    payload=doc_res.model_dump(mode="json"),
                    evidence_refs=doc_res.evidence_refs,
                )

            if request.tool_name == "kg_traverse":
                if self._kg_tool is None:
                    raise InsightOpsError("KnowledgeGraphTool is not configured in ToolRegistry.")
                entity_query = str(request.args.get("entity_query", ""))
                target_query_raw = request.args.get("target_query")
                target_query = str(target_query_raw) if target_query_raw else None
                relation_type_raw = request.args.get("relation_type")
                relation_type = str(relation_type_raw) if relation_type_raw else None
                max_hops_raw = request.args.get("max_hops")
                max_hops = int(max_hops_raw) if max_hops_raw is not None else 3
                kg_res = await self._kg_tool.traverse(
                    entity_query,
                    target_query=target_query,
                    relation_type=relation_type,
                    max_hops=max_hops,
                    check_conflicts=bool(request.args.get("check_conflicts", True)),
                )
                return ToolExecutionRecord(
                    tool_name="kg_traverse",
                    args=dict(request.args),
                    fingerprint=fingerprint,
                    success=True,
                    summary=(
                        f"KG traversal matched {len(kg_res.matched_nodes)} node(s), "
                        f"{len(kg_res.edges)} edge(s), "
                        f"{len(kg_res.derived_conflicts)} conflict(s)."
                    ),
                    payload=kg_res.model_dump(mode="json"),
                    evidence_refs=kg_res.evidence_refs,
                )

            raise InsightOpsError(f"Unknown tool: {request.tool_name}")
        except Exception as exc:
            return ToolExecutionRecord(
                tool_name=request.tool_name,
                args=dict(request.args),
                fingerprint=fingerprint,
                success=False,
                summary=f"{request.tool_name} failed: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
