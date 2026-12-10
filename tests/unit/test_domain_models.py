"""Unit tests for canonical domain models and epistemic invariants."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from insightops.domain import (
    AliasMatchMethod,
    Claim,
    ContradictionWitness,
    Entity,
    EntityAlias,
    EntityResolutionResult,
    EntityType,
    EpistemicStatus,
    EvidenceRef,
    EvidenceSourceType,
    Hypothesis,
    KGEdge,
    KGNode,
    normalize_entity_name,
)


def _sql_evidence() -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id="sql:quarterly_margin_query",
        content_hash="abcdef1234567890",
        row_digest="0123456789abcdef",
        excerpt="North America gross margin = 41.2%",
    )


def _doc_evidence() -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id="doc:q3_board_deck.pdf",
        content_hash="1122334455667788",
        char_start=120,
        char_end=265,
        page_number=4,
        excerpt="COGS increased due to expedited freight.",
    )


def _kg_evidence() -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.KG,
        source_id="kg:edge_supply_chain",
        content_hash="9988776655443322",
    )


def test_evidence_ref_validation_by_source_type() -> None:
    """EvidenceRef enforces provenance fields per source type and immutability."""
    sql_ref = _sql_evidence()
    doc_ref = _doc_evidence()
    kg_ref = _kg_evidence()

    assert sql_ref.row_digest == "0123456789abcdef"
    assert doc_ref.char_start == 120 and doc_ref.char_end == 265
    assert kg_ref.source_type == EvidenceSourceType.KG

    with pytest.raises(ValidationError):
        sql_ref.excerpt = "mutated"  # type: ignore[misc]

    # SQL requires row_digest and forbids character spans
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.SQL,
            source_id="sql:bad",
            content_hash="abcdef12",
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.SQL,
            source_id="sql:bad",
            content_hash="abcdef12",
            row_digest="12345678",
            char_start=0,
            char_end=10,
        )

    # Document requires valid char_start < char_end and forbids row_digest
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.DOCUMENT,
            source_id="doc:bad",
            content_hash="abcdef12",
            row_digest="12345678",
            char_start=0,
            char_end=10,
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.DOCUMENT,
            source_id="doc:bad",
            content_hash="abcdef12",
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.DOCUMENT,
            source_id="doc:bad",
            content_hash="abcdef12",
            char_start=50,
            char_end=50,
        )

    # KG forbids both row_digest and char spans
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.KG,
            source_id="kg:bad",
            content_hash="abcdef12",
            row_digest="12345678",
        )

    # Blank source_id, naive datetime, and non-hex hash fail
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.KG,
            source_id="   ",
            content_hash="abcdef12",
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.KG,
            source_id="kg:naive",
            content_hash="abcdef12",
            retrieved_at=datetime(2026, 1, 1, 12, 0),
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type=EvidenceSourceType.KG,
            source_id="kg:nonhex",
            content_hash="zzzzzzzz",
        )


def test_entity_and_alias_normalization() -> None:
    """Entity, EntityAlias, and normalize_entity_name behave deterministically."""
    assert normalize_entity_name("  Acme, Corp. (NA) — Q3! ") == "acme corp na q3"

    entity = Entity(
        entity_type=EntityType.ORGANIZATION,
        canonical_name="  Acme Robotics Inc. ",
        description="Core manufacturing subsidiary",
        attributes={"tier": "enterprise"},
    )
    assert entity.canonical_name == "Acme Robotics Inc."

    alias = EntityAlias(
        entity_id=entity.id,
        alias="Acme Robotics",
        match_method=AliasMatchMethod.NORMALIZED,
        confidence=0.95,
    )
    result = EntityResolutionResult(
        entity=entity,
        matched_alias=alias.alias,
        match_method=alias.match_method,
        confidence=alias.confidence,
    )
    assert result.entity.id == entity.id

    with pytest.raises(ValidationError):
        Entity(entity_type=EntityType.PRODUCT, canonical_name="   ")
    with pytest.raises(ValidationError):
        EntityAlias(entity_id=entity.id, alias="   ")
    with pytest.raises(ValidationError):
        Entity(
            entity_type=EntityType.PRODUCT,
            canonical_name="Widget",
            created_at=datetime(2026, 1, 1),
        )
    with pytest.raises(ValidationError):
        EntityAlias(
            entity_id=entity.id,
            alias="Widget",
            created_at=datetime(2026, 1, 1),
        )


def test_kg_node_and_edge_invariants() -> None:
    """KGNode and KGEdge enforce temporal bounds, provenance, and no self-loops."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=30)

    node_a = KGNode(
        node_type=EntityType.REGION,
        label="North America",
        valid_from=t0,
        valid_to=t1,
        evidence=(_sql_evidence(),),
    )
    node_b = KGNode(
        node_type=EntityType.METRIC,
        label="Gross Margin",
    )
    edge = KGEdge(
        source_node_id=node_a.id,
        target_node_id=node_b.id,
        relation_type="IMPACTS",
        weight=0.8,
        valid_from=t0,
        valid_to=t1,
        evidence=(_doc_evidence(),),
    )
    assert edge.relation_type == "IMPACTS"

    # Self-loop rejected
    with pytest.raises(ValidationError):
        KGEdge(
            source_node_id=node_a.id,
            target_node_id=node_a.id,
            relation_type="SELF",
            evidence=(_doc_evidence(),),
        )

    # Inverted temporal bounds rejected
    with pytest.raises(ValidationError):
        KGNode(node_type=EntityType.EVENT, label="Bad", valid_from=t1, valid_to=t0)
    with pytest.raises(ValidationError):
        KGEdge(
            source_node_id=node_a.id,
            target_node_id=node_b.id,
            relation_type="IMPACTS",
            valid_from=t1,
            valid_to=t0,
            evidence=(_doc_evidence(),),
        )

    # Naive temporal timestamps and missing evidence rejected
    with pytest.raises(ValidationError):
        KGNode(node_type=EntityType.EVENT, label="Naive", valid_from=datetime(2026, 1, 1))
    with pytest.raises(ValidationError):
        KGEdge(
            source_node_id=node_a.id,
            target_node_id=node_b.id,
            relation_type="IMPACTS",
            evidence=(),
        )
    with pytest.raises(ValidationError):
        KGNode(node_type=EntityType.EVENT, label="   ")
    with pytest.raises(ValidationError):
        KGEdge(
            source_node_id=node_a.id,
            target_node_id=node_b.id,
            relation_type="   ",
            evidence=(_doc_evidence(),),
        )
    with pytest.raises(ValidationError):
        KGEdge(
            source_node_id=node_a.id,
            target_node_id=node_b.id,
            relation_type="IMPACTS",
            valid_from=datetime(2026, 1, 1),
            evidence=(_doc_evidence(),),
        )


def test_epistemic_claim_hypothesis_and_contradiction_witness() -> None:
    """Claims, hypotheses, and contradiction witnesses enforce epistemic rules."""
    verified_claim = Claim(
        statement="Enterprise segment revenue grew 12% QoQ.",
        status=EpistemicStatus.VERIFIED,
        confidence=0.98,
        evidence=(_sql_evidence(),),
    )
    refuting_claim = Claim(
        statement="Expedited freight increased COGS by $1.4M.",
        status=EpistemicStatus.REFUTED,
        confidence=0.92,
        evidence=(_doc_evidence(),),
    )

    hyp_ok = Hypothesis(
        title="Enterprise mix shift drove revenue growth",
        description="Higher enterprise seat adoption lifted revenue.",
        status=EpistemicStatus.VERIFIED,
        supporting_claims=(verified_claim,),
    )
    assert hyp_ok.status == EpistemicStatus.VERIFIED

    hyp_refuted = Hypothesis(
        title="Zero freight cost impact",
        description="Freight expenses stayed flat.",
        status=EpistemicStatus.REFUTED,
        refuting_claims=(refuting_claim,),
    )
    assert hyp_refuted.status == EpistemicStatus.REFUTED

    witness = ContradictionWitness(
        claim_a_id=verified_claim.id,
        claim_b_id=refuting_claim.id,
        rule_name="margin_conservation_check",
        explanation="Reported gross profit contradicts Revenue - COGS identity.",
        conflicting_evidence=(_sql_evidence(), _doc_evidence()),
    )
    assert witness.status == EpistemicStatus.CONTRADICTED

    # VERIFIED claim without evidence fails
    with pytest.raises(ValidationError):
        Claim(
            statement="Unsupported claim",
            status=EpistemicStatus.VERIFIED,
            evidence=(),
        )

    # VERIFIED hypothesis without a VERIFIED supporting claim fails
    unverified_claim = Claim(
        statement="Unverified statement",
        status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
    )
    with pytest.raises(ValidationError):
        Hypothesis(
            title="Bad verified hypothesis",
            description="No verified support",
            status=EpistemicStatus.VERIFIED,
            supporting_claims=(unverified_claim,),
        )

    # REFUTED hypothesis without refuting claims fails
    with pytest.raises(ValidationError):
        Hypothesis(
            title="Bad refuted hypothesis",
            description="Missing refutation",
            status=EpistemicStatus.REFUTED,
            refuting_claims=(),
        )

    # ContradictionWitness rejects identical claim IDs or wrong status
    same_id = uuid4()
    with pytest.raises(ValidationError):
        ContradictionWitness(
            claim_a_id=same_id,
            claim_b_id=same_id,
            rule_name="self_conflict",
            explanation="Invalid",
            conflicting_evidence=(_sql_evidence(),),
        )
    with pytest.raises(ValidationError):
        ContradictionWitness(
            claim_a_id=verified_claim.id,
            claim_b_id=refuting_claim.id,
            rule_name="wrong_status",
            explanation="Invalid status",
            status=EpistemicStatus.VERIFIED,
            conflicting_evidence=(_sql_evidence(),),
        )
