"""Safe Knowledge Graph tool combining PostgreSQL KG tables, NetworkX, and Datalog closure."""

from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from typing import Any

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.domain.knowledge_graph import KGEdge, KGNode
from insightops.intelligence.symbolic import (
    DEFAULT_CONFLICT_OF_INTEREST_RULES,
    DEFAULT_SUPPLY_CHAIN_RULES,
    DerivedFact,
    FactStore,
    RelationalFact,
    TemporalAndDatalogVerifier,
)
from insightops.persistence.database import DatabaseManager
from insightops.persistence.repositories import KnowledgeGraphRepository


class KGNeighborEdge(BaseModel):
    """Projected KG edge connecting two human-readable node labels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_id: str
    source_label: str
    target_label: str
    relation_type: str
    weight: float
    properties: dict[str, Any] = Field(default_factory=dict)


class KGQueryResult(BaseModel):
    """Structured result from KnowledgeGraphTool with paths, conflicts, and EvidenceRefs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_query: str = Field(min_length=1)
    matched_nodes: tuple[str, ...] = ()
    edges: tuple[KGNeighborEdge, ...] = ()
    paths: tuple[tuple[str, ...], ...] = ()
    derived_conflicts: tuple[DerivedFact, ...] = ()
    derived_impacts: tuple[DerivedFact, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()


def _default_kg_evidence(identifier: str, excerpt: str) -> EvidenceRef:
    digest = sha256(f"kg:{identifier}:{excerpt}".encode()).hexdigest()
    return EvidenceRef(
        source_type=EvidenceSourceType.KG,
        source_id=f"kg:{identifier}",
        content_hash=digest,
        excerpt=excerpt[:4000],
    )


class KnowledgeGraphTool:
    """Read-only KG traversal, NetworkX path finder, and Datalog conflict-of-interest analyzer."""

    name: str = "kg_traverse"
    description: str = (
        "Inspect entity neighbors, temporal relationships, multi-hop impact paths, and "
        "transitive conflict-of-interest chains across the PostgreSQL + NetworkX Knowledge Graph."
    )

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        datalog_verifier: TemporalAndDatalogVerifier | None = None,
    ) -> None:
        self._db_manager = db_manager
        self._datalog = datalog_verifier or TemporalAndDatalogVerifier()

    async def get_entity_catalog(self, *, limit: int = 20) -> list[tuple[str, str]]:
        """List existing Knowledge Graph `(label, node_type)` entries via read-only session."""
        async with self._db_manager.readonly_session() as session:
            repo = KnowledgeGraphRepository(session)
            nodes = await repo.list_nodes()
        seen: set[str] = set()
        catalog: list[tuple[str, str]] = []
        for node in sorted(nodes, key=lambda n: n.label.lower()):
            if node.label not in seen:
                seen.add(node.label)
                catalog.append((node.label, node.node_type.value))
            if len(catalog) >= limit:
                break
        return catalog

    async def traverse(
        self,
        entity_query: str,
        *,
        target_query: str | None = None,
        relation_type: str | None = None,
        as_of: datetime | None = None,
        max_hops: int = 3,
        check_conflicts: bool = True,
    ) -> KGQueryResult:
        """Load temporal KG subgraph via read-only session, project to NetworkX, and run Datalog."""
        cleaned_query = entity_query.strip()
        if not cleaned_query:
            raise ResourceValidationError(
                "KG entity_query must not be blank.",
                details={"reason": "empty_entity_query"},
            )
        if max_hops < 1 or max_hops > 6:
            raise ResourceValidationError(
                f"max_hops must be between 1 and 6 (got {max_hops}).",
                details={"max_hops": max_hops},
            )

        async with self._db_manager.readonly_session() as session:
            repo = KnowledgeGraphRepository(session)
            nodes = await repo.list_nodes(as_of=as_of)
            edges_by_id: dict[str, KGEdge] = {}
            for node in nodes:
                node_edges = await repo.get_edges_for_node(
                    node.id,
                    direction="outgoing",
                    relation_type=relation_type,
                    as_of=as_of,
                )
                for edge in node_edges:
                    edges_by_id[str(edge.id)] = edge

        return self._analyze_subgraph(
            entity_query=cleaned_query,
            target_query=target_query,
            nodes=nodes,
            edges=list(edges_by_id.values()),
            max_hops=max_hops,
            check_conflicts=check_conflicts,
        )

    def _analyze_subgraph(
        self,
        *,
        entity_query: str,
        target_query: str | None,
        nodes: Sequence[KGNode],
        edges: Sequence[KGEdge],
        max_hops: int = 3,
        check_conflicts: bool,
    ) -> KGQueryResult:
        node_by_id = {node.id: node for node in nodes}
        query_lower = entity_query.strip().lower()

        matched = [
            node
            for node in nodes
            if query_lower in node.label.lower() or query_lower == str(node.id).lower()
        ]
        matched_labels = tuple(sorted({node.label for node in matched}))

        graph: Any = nx.DiGraph()
        fact_store = FactStore()
        projected_edges: list[KGNeighborEdge] = []
        evidence_map: dict[str, EvidenceRef] = {}

        for node in matched:
            for ref in node.evidence:
                evidence_map[str(ref.id)] = ref

        for edge in edges:
            src = node_by_id.get(edge.source_node_id)
            dst = node_by_id.get(edge.target_node_id)
            if src is None or dst is None:
                continue
            graph.add_edge(
                src.label,
                dst.label,
                relation_type=edge.relation_type,
                edge_id=str(edge.id),
                weight=edge.weight,
            )
            edge_evidence = (
                edge.evidence
                if edge.evidence
                else (
                    _default_kg_evidence(
                        str(edge.id),
                        f"{src.label} -[{edge.relation_type}]-> {dst.label}",
                    ),
                )
            )
            for ref in edge_evidence:
                evidence_map[str(ref.id)] = ref

            fact_store.add_relation(
                RelationalFact(
                    fact_id=f"kg_edge:{edge.id}",
                    predicate=edge.relation_type,
                    subject=src.label,
                    target=dst.label,
                    evidence=edge_evidence,
                )
            )
            projected_edges.append(
                KGNeighborEdge(
                    edge_id=str(edge.id),
                    source_label=src.label,
                    target_label=dst.label,
                    relation_type=edge.relation_type,
                    weight=edge.weight,
                    properties=dict(edge.properties),
                )
            )

        paths: list[tuple[str, ...]] = []
        if target_query:
            target_lower = target_query.strip().lower()
            target_labels = [n.label for n in nodes if target_lower in n.label.lower()]
            for src_label in matched_labels:
                for dst_label in target_labels:
                    if src_label in graph and dst_label in graph and src_label != dst_label:
                        for path in nx.all_simple_paths(
                            graph, src_label, dst_label, cutoff=max_hops
                        ):
                            paths.append(tuple(str(p) for p in path))
        else:
            rev_graph: Any = graph.reverse(copy=False)
            for src_label in matched_labels:
                if src_label not in graph:
                    continue
                fwd_paths: dict[str, list[str]] = nx.single_source_shortest_path(
                    graph, src_label, cutoff=max_hops
                )
                for dst_label, path in sorted(fwd_paths.items()):
                    if dst_label != src_label:
                        paths.append(tuple(str(p) for p in path))
                bwd_paths: dict[str, list[str]] = nx.single_source_shortest_path(
                    rev_graph, src_label, cutoff=max_hops
                )
                for upstream_label, rev_path in sorted(bwd_paths.items()):
                    if upstream_label != src_label:
                        paths.append(tuple(str(p) for p in reversed(rev_path)))

        derived_conflicts: tuple[DerivedFact, ...] = ()
        derived_impacts: tuple[DerivedFact, ...] = ()
        if check_conflicts and fact_store.relational_facts:
            rules = (*DEFAULT_CONFLICT_OF_INTEREST_RULES, *DEFAULT_SUPPLY_CHAIN_RULES)
            evaluation = self._datalog.evaluate_datalog(fact_store, rules)
            derived_conflicts = tuple(
                df
                for df in evaluation.derived_facts
                if df.predicate in {"CONFLICT_OF_INTEREST", "SUPPLY_CHAIN_RISK"}
            )
            derived_impacts = tuple(
                df for df in evaluation.derived_facts if df.predicate == "IMPACTS"
            )

        # Keep edges incident to matched nodes, along multi-hop paths, or proving derived risks
        if matched_labels:
            matched_set = set(matched_labels)
            conflict_edge_ids = {
                fid.removeprefix("kg_edge:") for c in derived_conflicts for fid in c.source_fact_ids
            }
            path_nodes = {node for path in paths for node in path}
            relevant_edges = tuple(
                e
                for e in projected_edges
                if e.source_label in matched_set
                or e.target_label in matched_set
                or e.edge_id in conflict_edge_ids
                or (e.source_label in path_nodes and e.target_label in path_nodes)
                or any(
                    e.source_label in c.terms or e.target_label in c.terms
                    for c in derived_conflicts
                )
            )
        else:
            relevant_edges = ()
            derived_conflicts = ()
            derived_impacts = ()
            evidence_map.clear()

        return KGQueryResult(
            entity_query=entity_query,
            matched_nodes=matched_labels,
            edges=relevant_edges,
            paths=tuple(sorted(set(paths))),
            derived_conflicts=derived_conflicts,
            derived_impacts=derived_impacts,
            evidence_refs=tuple(evidence_map.values()),
        )
