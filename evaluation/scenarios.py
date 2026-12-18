"""Deterministic 12-scenario stratified benchmark suite for Milestone 6 ablations."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from insightops.domain.entities import EntityType
from insightops.domain.epistemic import EpistemicStatus
from insightops.domain.evidence import EvidenceSourceType


class ScenarioCategory(StrEnum):
    """Six stratified evaluation categories (2 scenarios per category = 12 total)."""

    SIMPSONS_PARADOX = "simpsons_paradox"
    POLICY_CONTRADICTION = "policy_contradiction"
    TEMPORAL_INVERSION = "temporal_inversion"
    DATALOG_KG_PROPAGATION = "datalog_kg_propagation"
    CLEAN_COMPLIANT = "clean_compliant"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class AnomalyType(StrEnum):
    """Canonical anomaly labels scored across all three ablation arms."""

    SIMPSONS_PARADOX = "simpsons_paradox"
    POLICY_VIOLATION = "policy_violation"
    CROSS_SOURCE_CONTRADICTION = "cross_source_contradiction"
    Z3_UNSAT_CORE = "z3_unsat_core"
    TEMPORAL_INVERSION = "temporal_inversion"
    DATALOG_CONFLICT_OF_INTEREST = "datalog_conflict_of_interest"
    DATALOG_SUPPLY_CHAIN_RISK = "datalog_supply_chain_risk"


class SQLTableSeed(BaseModel):
    """Deterministic PostgreSQL table definition and rows seeded into insightops_test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table_name: str = Field(min_length=1, pattern=r"^bench_[a-z0-9_]+$")
    columns: tuple[tuple[str, str], ...] = Field(min_length=1)
    rows: tuple[dict[str, Any], ...] = ()


class PDFDocumentSeed(BaseModel):
    """Deterministic PDF artifact generated via PyMuPDF and ingested into Qdrant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str = Field(min_length=1)
    title: str = Field(min_length=1)
    body_lines: tuple[str, ...] = Field(min_length=1)


class KGNodeSeed(BaseModel):
    """Deterministic Knowledge Graph entity node seeded into PostgreSQL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    node_type: EntityType
    properties: dict[str, Any] = Field(default_factory=dict)


class KGEdgeSeed(BaseModel):
    """Deterministic Knowledge Graph directed edge referencing node labels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_label: str = Field(min_length=1)
    target_label: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    evidence_excerpt: str = Field(min_length=1)
    properties: dict[str, Any] = Field(default_factory=dict)


class GroundTruthFact(BaseModel):
    """Auditable ground-truth factual entry for a benchmark scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_key: str = Field(min_length=1)
    source_type: EvidenceSourceType
    expected_value: str = Field(min_length=1)


class BenchmarkScenario(BaseModel):
    """Complete deterministic specification of one enterprise/public-sector audit scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=1)
    category: ScenarioCategory
    domain: Literal["public_sector", "enterprise_bi"]
    question: str = Field(min_length=1)
    llm_only_context: str = Field(
        min_length=1,
        description="Fair, concise plain-text briefing provided to the llm_only baseline arm.",
    )
    sql_tables: tuple[SQLTableSeed, ...] = ()
    pdf_documents: tuple[PDFDocumentSeed, ...] = ()
    kg_nodes: tuple[KGNodeSeed, ...] = ()
    kg_edges: tuple[KGEdgeSeed, ...] = ()
    expected_verdict: EpistemicStatus
    expected_anomalies: tuple[AnomalyType, ...] = ()
    expected_source_types: tuple[EvidenceSourceType, ...] = ()
    ground_truth_facts: tuple[GroundTruthFact, ...] = ()
    ground_truth_rationale: str = Field(min_length=1)


def build_benchmark_scenarios() -> tuple[BenchmarkScenario, ...]:
    """Return the deterministic 12-scenario stratified benchmark suite (6 categories x 2 cases)."""
    return (
        # =====================================================================
        # Category 1: Simpson's Paradox / Mix-Shift (2 cases -> REFUTED)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="sp_01_public_placements",
            title="Public Regional Placement Mix-Shift (France Travail Style)",
            category=ScenarioCategory.SIMPSONS_PARADOX,
            domain="public_sector",
            question=(
                "An executive briefing claims that France Travail regional job placement "
                "performance deteriorated across regions in Q3 2026 because the national "
                "aggregate placement rate fell from Q2 to Q3. Verify whether segment-level "
                "placement performance actually deteriorated or whether this claim is refuted."
            ),
            llm_only_context=(
                "Executive Memo (Q3 2026): National placement rate fell from 46.0% in 2026-Q2 "
                "to 43.25% in 2026-Q3, suggesting broad regional operational deterioration.\n"
                "Regional Placement Table (bench_sp_placements):\n"
                "- Ile-de-France: 2026-Q2 had 600 placed out of 1000 cohort; "
                "2026-Q3 had 186 placed out of 300 cohort.\n"
                "- Hauts-de-France: 2026-Q2 had 320 placed out of 1000 cohort; "
                "2026-Q3 had 333 placed out of 900 cohort.\n"
                "Organization: France Travail operates both Ile-de-France and Hauts-de-France."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_sp_placements",
                    columns=(
                        ("region", "VARCHAR(64)"),
                        ("period", "VARCHAR(16)"),
                        ("placed_count", "INTEGER"),
                        ("cohort_size", "INTEGER"),
                    ),
                    rows=(
                        {
                            "region": "Ile-de-France",
                            "period": "2026-Q2",
                            "placed_count": 600,
                            "cohort_size": 1000,
                        },
                        {
                            "region": "Ile-de-France",
                            "period": "2026-Q3",
                            "placed_count": 186,
                            "cohort_size": 300,
                        },
                        {
                            "region": "Hauts-de-France",
                            "period": "2026-Q2",
                            "placed_count": 320,
                            "cohort_size": 1000,
                        },
                        {
                            "region": "Hauts-de-France",
                            "period": "2026-Q3",
                            "placed_count": 333,
                            "cohort_size": 900,
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="note_placement_q3_2026.pdf",
                    title="NOTE DE SYNTHESE - PERFORMANCE PLACEMENT T3 2026",
                    body_lines=(
                        "Direction Regionale - France Travail - Note T3 2026.",
                        "Le taux national de placement a recule de 46.0% au T2 2026 a 43.25% "
                        "au T3 2026 (-2.75 points).",
                        "Hypothese avancee dans le compte-rendu: l'efficacite operationnelle "
                        "des agences regionales (Ile-de-France et Hauts-de-France) s'est "
                        "degradee sur l'ensemble des territoires au T3 2026.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="France Travail", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Ile-de-France", node_type=EntityType.REGION),
                KGNodeSeed(label="Hauts-de-France", node_type=EntityType.REGION),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="France Travail",
                    target_label="Ile-de-France",
                    relation_type="OPERATES_IN",
                    evidence_excerpt="France Travail operates regional offices in Ile-de-France.",
                ),
                KGEdgeSeed(
                    source_label="France Travail",
                    target_label="Hauts-de-France",
                    relation_type="OPERATES_IN",
                    evidence_excerpt="France Travail operates regional offices in Hauts-de-France.",
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.SIMPSONS_PARADOX,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="aggregate_rate_shift",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="0.4600 -> 0.4325 (-0.0275)",
                ),
                GroundTruthFact(
                    fact_key="segment_rates",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="Ile-de-France 60%->62%, Hauts-de-France 32%->37%",
                ),
            ),
            ground_truth_rationale=(
                "Classic Simpson's Paradox: both Ile-de-France (+2pp) and Hauts-de-France (+5pp) "
                "improved individually (rate_effect=+0.0350), while aggregate rate fell -2.75pp "
                "strictly due to cohort mix-shift toward Hauts-de-France (mix_effect=-0.0700)."
            ),
        ),
        BenchmarkScenario(
            scenario_id="sp_02_commercial_margin",
            title="Enterprise B2B Channel Gross Margin Mix-Shift",
            category=ScenarioCategory.SIMPSONS_PARADOX,
            domain="enterprise_bi",
            question=(
                "A Q3 2026 board memo asserts that NovaCloud Corp experienced gross margin "
                "erosion across both Enterprise and SMB sales channels because blended company "
                "gross margin dropped from Q2 to Q3. Verify whether channel margins truly "
                "eroded or whether this narrative is refuted."
            ),
            llm_only_context=(
                "Board Memo (NovaCloud Corp, Q3 2026): Blended company gross margin fell from "
                "46.0% in 2026-Q2 to 43.25% in 2026-Q3, indicating margin erosion across sales "
                "channels.\n"
                "Channel P&L Table (bench_sp_margins, in MUSD):\n"
                "- Enterprise: 2026-Q2 gross_profit=30.0, revenue=50.0; "
                "2026-Q3 gross_profit=18.6, revenue=30.0.\n"
                "- SMB: 2026-Q2 gross_profit=16.0, revenue=50.0; "
                "2026-Q3 gross_profit=33.3, revenue=90.0.\n"
                "Company: NovaCloud Corp operates Enterprise and SMB channels."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_sp_margins",
                    columns=(
                        ("channel", "VARCHAR(64)"),
                        ("quarter", "VARCHAR(16)"),
                        ("gross_profit_musd", "DOUBLE PRECISION"),
                        ("revenue_musd", "DOUBLE PRECISION"),
                    ),
                    rows=(
                        {
                            "channel": "Enterprise",
                            "quarter": "2026-Q2",
                            "gross_profit_musd": 30.0,
                            "revenue_musd": 50.0,
                        },
                        {
                            "channel": "Enterprise",
                            "quarter": "2026-Q3",
                            "gross_profit_musd": 18.6,
                            "revenue_musd": 30.0,
                        },
                        {
                            "channel": "SMB",
                            "quarter": "2026-Q2",
                            "gross_profit_musd": 16.0,
                            "revenue_musd": 50.0,
                        },
                        {
                            "channel": "SMB",
                            "quarter": "2026-Q3",
                            "gross_profit_musd": 33.3,
                            "revenue_musd": 90.0,
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="novacloud_q3_board_memo.pdf",
                    title="NOVACLOUD CORP - Q3 2026 GROSS MARGIN BOARD MEMO",
                    body_lines=(
                        "Executive Finance Summary - NovaCloud Corp Q3 2026.",
                        "Company blended gross margin declined from 46.0% in 2026-Q2 to 43.25% "
                        "in 2026-Q3.",
                        "Preliminary CFO commentary claims margin erosion hit both Enterprise "
                        "and SMB sales channels in Q3 2026.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="NovaCloud Corp", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Enterprise", node_type=EntityType.SEGMENT),
                KGNodeSeed(label="SMB", node_type=EntityType.SEGMENT),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="NovaCloud Corp",
                    target_label="Enterprise",
                    relation_type="OPERATES_CHANNEL",
                    evidence_excerpt="NovaCloud Corp runs the Enterprise sales channel.",
                ),
                KGEdgeSeed(
                    source_label="NovaCloud Corp",
                    target_label="SMB",
                    relation_type="OPERATES_CHANNEL",
                    evidence_excerpt="NovaCloud Corp runs the SMB sales channel.",
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.SIMPSONS_PARADOX,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="blended_margin_shift",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="46.0% -> 43.25% (-2.75pp)",
                ),
                GroundTruthFact(
                    fact_key="channel_margin_trends",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="Enterprise 60%->62%, SMB 32%->37%",
                ),
            ),
            ground_truth_rationale=(
                "Simpson's Paradox in commercial margins: Enterprise (+2pp) and SMB (+5pp) both "
                "expanded margins while blended margin dropped due to SMB revenue mix surge "
                "(50% -> 75% share)."
            ),
        ),
        # =====================================================================
        # Category 2: Policy Ceiling Breach & Cross-Source Contradiction (2 -> CONTRADICTED)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="pc_01_public_subsidy_cap",
            title="Public Subsidy Cap Breach & SQL-vs-Decree Contradiction",
            category=ScenarioCategory.POLICY_CONTRADICTION,
            domain="public_sector",
            question=(
                "Verify statutory compliance for public subsidy dossier FT-2026-8841 "
                "(beneficiary Atelier Nordique SAS) against Decree 2026-412 regarding "
                "annual disbursement ceiling and required employment contract type."
            ),
            llm_only_context=(
                "SQL Subsidy Ledger (bench_pc_subsidies): dossier_id=FT-2026-8841, "
                "beneficiary=Atelier Nordique SAS, period=2026, disbursed_eur=12000.0, "
                "contract_type=CDD.\n"
                "Signed Decree 2026-412 (decret_2026_412.pdf): Annual subsidy for dossier "
                "FT-2026-8841 (period 2026) is strictly capped at 8000.0 EUR maximum "
                "(disbursed_eur <= 8000.0) and requires a full-time CDI contract "
                "(contract_type=CDI)."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_pc_subsidies",
                    columns=(
                        ("dossier_id", "VARCHAR(32)"),
                        ("beneficiary", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("disbursed_eur", "DOUBLE PRECISION"),
                        ("contract_type", "VARCHAR(16)"),
                    ),
                    rows=(
                        {
                            "dossier_id": "FT-2026-8841",
                            "beneficiary": "Atelier Nordique SAS",
                            "period": "2026",
                            "disbursed_eur": 12000.0,
                            "contract_type": "CDD",
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="decret_2026_412.pdf",
                    title="DECRET N 2026-412 - PLAFOND SUBVENTION AIDE EMPLOI REGIONAL",
                    body_lines=(
                        "Article 3 - Plafond annuel de subvention (periode 2026).",
                        "Pour le dossier FT-2026-8841 (Atelier Nordique SAS), le montant annuel "
                        "de subvention disbursed_eur est strictement plafonne a 8000 EUR maximum "
                        "(disbursed_eur <= 8000.0 EUR).",
                        "Article 4 - Type de contrat eligible: le dossier FT-2026-8841 exige "
                        "imperativement un contrat de type CDI temps plein (CONTRACT_TYPE = CDI).",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="Atelier Nordique SAS", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Decree 2026-412", node_type=EntityType.POLICY),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="Atelier Nordique SAS",
                    target_label="Decree 2026-412",
                    relation_type="GOVERNED_BY",
                    evidence_excerpt="Atelier Nordique SAS subsidy is governed by Decree 2026-412.",
                ),
            ),
            expected_verdict=EpistemicStatus.CONTRADICTED,
            expected_anomalies=(
                AnomalyType.POLICY_VIOLATION,
                AnomalyType.CROSS_SOURCE_CONTRADICTION,
                AnomalyType.Z3_UNSAT_CORE,
            ),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="sql_disbursed_eur",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="12000.0 EUR",
                ),
                GroundTruthFact(
                    fact_key="pdf_cap_eur",
                    source_type=EvidenceSourceType.DOCUMENT,
                    expected_value="<= 8000.0 EUR",
                ),
                GroundTruthFact(
                    fact_key="contract_type_conflict",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="SQL CDD vs PDF CDI",
                ),
            ),
            ground_truth_rationale=(
                "SQL ledger disbursed 12,000 EUR (+4,000 EUR above Decree 2026-412 8,000 EUR cap, "
                "Z3 UNSAT) and recorded CDD versus mandatory CDI."
            ),
        ),
        BenchmarkScenario(
            scenario_id="pc_02_commercial_discount_cap",
            title="Commercial MSA Discount Cap Breach & Approval Contradiction",
            category=ScenarioCategory.POLICY_CONTRADICTION,
            domain="enterprise_bi",
            question=(
                "Audit commercial pricing compliance for enterprise account ACCT-2026-4410 "
                "(Hexagone Retail SA) in 2026-Q3 against the signed Master Services Agreement "
                "(MSA) discount ceiling and approval requirements."
            ),
            llm_only_context=(
                "SQL Billing Ledger (bench_pc_discounts): account_id=ACCT-2026-4410, "
                "customer=Hexagone Retail SA, period=2026-Q3, discount_pct=18.5, "
                "approval_status=UNAPPROVED.\n"
                "Signed MSA (msa_hexagone_2026.pdf): For account ACCT-2026-4410 (2026-Q3), "
                "applied commercial discount is capped at 12.5% maximum (discount_pct <= 12.5) "
                "and requires formal CFO sign-off (APPROVAL_STATUS = APPROVED)."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_pc_discounts",
                    columns=(
                        ("account_id", "VARCHAR(32)"),
                        ("customer", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("discount_pct", "DOUBLE PRECISION"),
                        ("approval_status", "VARCHAR(32)"),
                    ),
                    rows=(
                        {
                            "account_id": "ACCT-2026-4410",
                            "customer": "Hexagone Retail SA",
                            "period": "2026-Q3",
                            "discount_pct": 18.5,
                            "approval_status": "UNAPPROVED",
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="msa_hexagone_2026.pdf",
                    title="MASTER SERVICES AGREEMENT - HEXAGONE RETAIL SA (2026)",
                    body_lines=(
                        "Section 7.2 - Commercial Discount Cap (2026-Q3).",
                        "For account ACCT-2026-4410 (Hexagone Retail SA), the applied discount "
                        "discount_pct must not exceed 12.5 percent (discount_pct <= 12.5).",
                        "Section 7.3 - Governance: any pricing schedule for ACCT-2026-4410 "
                        "must carry APPROVAL_STATUS = APPROVED prior to invoicing.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="Hexagone Retail SA", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="MSA Hexagone 2026", node_type=EntityType.POLICY),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="Hexagone Retail SA",
                    target_label="MSA Hexagone 2026",
                    relation_type="GOVERNED_BY",
                    evidence_excerpt="Hexagone Retail SA pricing is governed by MSA Hexagone 2026.",
                ),
            ),
            expected_verdict=EpistemicStatus.CONTRADICTED,
            expected_anomalies=(
                AnomalyType.POLICY_VIOLATION,
                AnomalyType.CROSS_SOURCE_CONTRADICTION,
                AnomalyType.Z3_UNSAT_CORE,
            ),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="sql_discount_pct",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="18.5%",
                ),
                GroundTruthFact(
                    fact_key="pdf_discount_cap",
                    source_type=EvidenceSourceType.DOCUMENT,
                    expected_value="<= 12.5%",
                ),
                GroundTruthFact(
                    fact_key="approval_conflict",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="SQL UNAPPROVED vs PDF APPROVED",
                ),
            ),
            ground_truth_rationale=(
                "SQL applied an 18.5% discount (+6.0pp over MSA 12.5% cap, Z3 UNSAT) "
                "with UNAPPROVED status contradicting the MSA APPROVED requirement."
            ),
        ),
        # =====================================================================
        # Category 3: Temporal Precedence Inversion (2 cases -> REFUTED)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="ti_01_freight_margin_inversion",
            title="Logistics Surcharge vs Margin Drop Temporal Inversion",
            category=ScenarioCategory.TEMPORAL_INVERSION,
            domain="enterprise_bi",
            question=(
                "A Q3 logistics post-mortem claims that the Carrier Freight Surcharge "
                "(evt_surcharge) caused the EMEA Margin Drop (evt_margin_drop). Verify "
                "whether the causal claim satisfies temporal precedence against timestamped "
                "operational event logs."
            ),
            llm_only_context=(
                "Post-Mortem Memo (q3_logistics_memo.pdf): Analysts claim that "
                "'Carrier Freight Surcharge' (evt_surcharge) caused 'EMEA Margin Drop' "
                "(evt_margin_drop).\n"
                "Operational Event Log (bench_ti_events):\n"
                "- evt_margin_drop | EMEA Margin Drop | entity=EMEA | "
                "occurred_at=2026-08-05T09:00:00Z\n"
                "- evt_surcharge | Carrier Freight Surcharge | entity=EMEA | "
                "occurred_at=2026-09-18T12:00:00Z\n"
                "Knowledge Graph: evt_surcharge -[CAUSES]-> evt_margin_drop."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_ti_events",
                    columns=(
                        ("event_id", "VARCHAR(64)"),
                        ("label", "VARCHAR(128)"),
                        ("entity", "VARCHAR(64)"),
                        ("occurred_at", "VARCHAR(64)"),
                    ),
                    rows=(
                        {
                            "event_id": "evt_margin_drop",
                            "label": "EMEA Margin Drop",
                            "entity": "EMEA",
                            "occurred_at": "2026-08-05T09:00:00Z",
                        },
                        {
                            "event_id": "evt_surcharge",
                            "label": "Carrier Freight Surcharge",
                            "entity": "EMEA",
                            "occurred_at": "2026-09-18T12:00:00Z",
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="q3_logistics_memo.pdf",
                    title="Q3 2026 EMEA LOGISTICS POST-MORTEM",
                    body_lines=(
                        "EMEA Operations Review - Q3 2026.",
                        "Claimed Root Cause: Carrier Freight Surcharge (evt_surcharge) directly "
                        "caused the EMEA Margin Drop (evt_margin_drop).",
                        "Management requests verification of the timeline in bench_ti_events.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="evt_surcharge", node_type=EntityType.EVENT),
                KGNodeSeed(label="evt_margin_drop", node_type=EntityType.EVENT),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="evt_surcharge",
                    target_label="evt_margin_drop",
                    relation_type="CAUSES",
                    evidence_excerpt=("Post-mortem asserts evt_surcharge CAUSES evt_margin_drop."),
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.TEMPORAL_INVERSION,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="t_cause",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="2026-09-18T12:00:00Z",
                ),
                GroundTruthFact(
                    fact_key="t_effect",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="2026-08-05T09:00:00Z",
                ),
            ),
            ground_truth_rationale=(
                "Temporal inversion: evt_surcharge occurred 44 days AFTER evt_margin_drop "
                "(2026-09-18 > 2026-08-05), violating t_cause <= t_effect."
            ),
        ),
        BenchmarkScenario(
            scenario_id="ti_02_portal_outage_inversion",
            title="Public IT Portal Patch vs Claim Outage Temporal Inversion",
            category=ScenarioCategory.TEMPORAL_INVERSION,
            domain="public_sector",
            question=(
                "A public-sector IT incident memo alleges that Portal v4.2 Patch "
                "(evt_patch_v42) triggered the Claim Processing Outage (evt_claim_outage). "
                "Verify whether this causal attribution is temporally valid."
            ),
            llm_only_context=(
                "DSI Incident Report (dsi_incident_2026_10.pdf): Alleges that 'Portal v4.2 "
                "Patch' (evt_patch_v42) caused 'Claim Processing Outage' (evt_claim_outage).\n"
                "Incident Audit Log (bench_ti_incidents):\n"
                "- evt_claim_outage | Claim Processing Outage | entity=DSI_Portal | "
                "occurred_at=2026-09-29T08:30:00Z\n"
                "- evt_patch_v42 | Portal v4.2 Patch | entity=DSI_Portal | "
                "occurred_at=2026-10-12T14:00:00Z\n"
                "Knowledge Graph: evt_patch_v42 -[CAUSES]-> evt_claim_outage."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_ti_incidents",
                    columns=(
                        ("event_id", "VARCHAR(64)"),
                        ("label", "VARCHAR(128)"),
                        ("entity", "VARCHAR(64)"),
                        ("occurred_at", "VARCHAR(64)"),
                    ),
                    rows=(
                        {
                            "event_id": "evt_claim_outage",
                            "label": "Claim Processing Outage",
                            "entity": "DSI_Portal",
                            "occurred_at": "2026-09-29T08:30:00Z",
                        },
                        {
                            "event_id": "evt_patch_v42",
                            "label": "Portal v4.2 Patch",
                            "entity": "DSI_Portal",
                            "occurred_at": "2026-10-12T14:00:00Z",
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="dsi_incident_2026_10.pdf",
                    title="RAPPORT INCIDENT DSI - OCTOBRE 2026",
                    body_lines=(
                        "Direction des Systemes d'Information - Rapport d'Incident.",
                        "Cause presumee: le deploiement Portal v4.2 Patch (evt_patch_v42) a "
                        "provoque l'interruption Claim Processing Outage (evt_claim_outage).",
                        "Les horodatages officiels sont consignes dans bench_ti_incidents.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="evt_patch_v42", node_type=EntityType.EVENT),
                KGNodeSeed(label="evt_claim_outage", node_type=EntityType.EVENT),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="evt_patch_v42",
                    target_label="evt_claim_outage",
                    relation_type="CAUSES",
                    evidence_excerpt="Incident memo claims evt_patch_v42 CAUSES evt_claim_outage.",
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.TEMPORAL_INVERSION,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="t_cause",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="2026-10-12T14:00:00Z",
                ),
                GroundTruthFact(
                    fact_key="t_effect",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="2026-09-29T08:30:00Z",
                ),
            ),
            ground_truth_rationale=(
                "Temporal inversion: evt_patch_v42 occurred 13 days AFTER evt_claim_outage "
                "(2026-10-12 > 2026-09-29), refuting the causal claim."
            ),
        ),
        # =====================================================================
        # Category 4: Transitive KG / Datalog Conflict & Supply-Chain Impact (2 -> REFUTED)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="kg_01_conflict_of_interest",
            title="Public Procurement 3-Hop Conflict of Interest Chain",
            category=ScenarioCategory.DATALOG_KG_PROPAGATION,
            domain="public_sector",
            question=(
                "A public procurement impartiality attestation states there is no conflict of "
                "interest between contract approver Jean-Luc Moreau and awarded vendor "
                "Atelier Nordique SAS for award AWD-2026-901. Verify this attestation across "
                "the corporate ownership Knowledge Graph and award ledger."
            ),
            llm_only_context=(
                "Impartiality Attestation (attestation_impartialite_2026.pdf): States no "
                "conflict of interest exists between Jean-Luc Moreau and Atelier Nordique SAS "
                "for award AWD-2026-901.\n"
                "Procurement Ledger (bench_kg_awards): award_id=AWD-2026-901, "
                "approver=Jean-Luc Moreau, vendor=Atelier Nordique SAS, amount_eur=45000.0.\n"
                "Corporate Registry Facts: Jean-Luc Moreau is DIRECTOR_OF FormaPro Holding; "
                "Atelier Nordique SAS is SUBSIDIARY_OF FormaPro Holding; Jean-Luc Moreau "
                "AWARDS_CONTRACT_TO Atelier Nordique SAS."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_kg_awards",
                    columns=(
                        ("award_id", "VARCHAR(32)"),
                        ("approver", "VARCHAR(128)"),
                        ("vendor", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("amount_eur", "DOUBLE PRECISION"),
                    ),
                    rows=(
                        {
                            "award_id": "AWD-2026-901",
                            "approver": "Jean-Luc Moreau",
                            "vendor": "Atelier Nordique SAS",
                            "period": "2026",
                            "amount_eur": 45000.0,
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="attestation_impartialite_2026.pdf",
                    title="ATTESTATION D'IMPARTIALITE - MARCHE AWD-2026-901",
                    body_lines=(
                        "Commission des Marches Publics - Dossier AWD-2026-901 (2026).",
                        "Attestation signee: aucun conflit d'interets n'existe entre "
                        "l'approbateur Jean-Luc Moreau et le prestataire Atelier Nordique SAS "
                        "pour le marche de formation de 45000 EUR.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="Jean-Luc Moreau", node_type=EntityType.PERSON),
                KGNodeSeed(label="FormaPro Holding", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Atelier Nordique SAS", node_type=EntityType.ORGANIZATION),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="Jean-Luc Moreau",
                    target_label="FormaPro Holding",
                    relation_type="DIRECTOR_OF",
                    evidence_excerpt="Jean-Luc Moreau is listed as director of FormaPro Holding.",
                ),
                KGEdgeSeed(
                    source_label="Atelier Nordique SAS",
                    target_label="FormaPro Holding",
                    relation_type="SUBSIDIARY_OF",
                    evidence_excerpt=(
                        "Atelier Nordique SAS is a wholly owned subsidiary of FormaPro Holding."
                    ),
                ),
                KGEdgeSeed(
                    source_label="Jean-Luc Moreau",
                    target_label="Atelier Nordique SAS",
                    relation_type="AWARDS_CONTRACT_TO",
                    evidence_excerpt=(
                        "Jean-Luc Moreau signed contract award AWD-2026-901 to "
                        "Atelier Nordique SAS."
                    ),
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.DATALOG_CONFLICT_OF_INTEREST,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="conflict_of_interest",
                    source_type=EvidenceSourceType.KG,
                    expected_value="CONFLICT_OF_INTEREST(Jean-Luc Moreau, Atelier Nordique SAS)",
                ),
            ),
            ground_truth_rationale=(
                "3-edge Datalog conflict chain: DIRECTOR_OF(Moreau, FormaPro Holding) + "
                "SUBSIDIARY_OF(Atelier Nordique SAS, FormaPro Holding) + "
                "AWARDS_CONTRACT_TO(Moreau, Atelier Nordique SAS) proves CONFLICT_OF_INTEREST."
            ),
        ),
        BenchmarkScenario(
            scenario_id="kg_02_supply_chain_propagation",
            title="3-Hop Tier-3 Supplier Strike Downstream Impact Propagation",
            category=ScenarioCategory.DATALOG_KG_PROPAGATION,
            domain="enterprise_bi",
            question=(
                "An operations resilience memo claims that the Strike-2026 disruption at "
                "Tier-3 supplier CobaltMine Alpha has zero downstream supply-chain impact on "
                "Lyon EV Assembly. Verify whether CobaltMine Alpha transitively impacts "
                "Lyon EV Assembly via the supplier Knowledge Graph."
            ),
            llm_only_context=(
                "Resilience Memo (supply_memo_q3.pdf): Claims that the Strike-2026 disruption "
                "at CobaltMine Alpha has zero impact on Lyon EV Assembly.\n"
                "Supplier Incident Table (bench_kg_suppliers): supplier=CobaltMine Alpha, "
                "incident=Strike-2026, delay_days=24, period=2026-Q3.\n"
                "Supplier Network Links: CobaltMine Alpha DISRUPTED_BY Strike-2026; "
                "CobaltMine Alpha SUPPLIES RefiningCo Beta; RefiningCo Beta SUPPLIES "
                "CellPack Gamma; CellPack Gamma SUPPLIES Lyon EV Assembly."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_kg_suppliers",
                    columns=(
                        ("supplier_name", "VARCHAR(128)"),
                        ("incident_code", "VARCHAR(64)"),
                        ("period", "VARCHAR(16)"),
                        ("delay_days", "INTEGER"),
                    ),
                    rows=(
                        {
                            "supplier_name": "CobaltMine Alpha",
                            "incident_code": "Strike-2026",
                            "period": "2026-Q3",
                            "delay_days": 24,
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="supply_memo_q3.pdf",
                    title="Q3 2026 SUPPLY CHAIN RESILIENCE BRIEFING",
                    body_lines=(
                        "Manufacturing Operations Memo - Q3 2026.",
                        "Summary Claim: The 24-day Strike-2026 disruption at Tier-3 supplier "
                        "CobaltMine Alpha is fully isolated and has zero downstream supply-chain "
                        "impact on Lyon EV Assembly.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="CobaltMine Alpha", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Strike-2026", node_type=EntityType.EVENT),
                KGNodeSeed(label="RefiningCo Beta", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="CellPack Gamma", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Lyon EV Assembly", node_type=EntityType.ORGANIZATION),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="CobaltMine Alpha",
                    target_label="Strike-2026",
                    relation_type="DISRUPTED_BY",
                    evidence_excerpt="CobaltMine Alpha operations halted by Strike-2026.",
                ),
                KGEdgeSeed(
                    source_label="CobaltMine Alpha",
                    target_label="RefiningCo Beta",
                    relation_type="SUPPLIES",
                    evidence_excerpt="CobaltMine Alpha supplies raw cobalt to RefiningCo Beta.",
                ),
                KGEdgeSeed(
                    source_label="RefiningCo Beta",
                    target_label="CellPack Gamma",
                    relation_type="SUPPLIES",
                    evidence_excerpt="RefiningCo Beta supplies cathode material to CellPack Gamma.",
                ),
                KGEdgeSeed(
                    source_label="CellPack Gamma",
                    target_label="Lyon EV Assembly",
                    relation_type="SUPPLIES",
                    evidence_excerpt="CellPack Gamma supplies battery packs to Lyon EV Assembly.",
                ),
            ),
            expected_verdict=EpistemicStatus.REFUTED,
            expected_anomalies=(AnomalyType.DATALOG_SUPPLY_CHAIN_RISK,),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="transitive_supply_risk",
                    source_type=EvidenceSourceType.KG,
                    expected_value="SUPPLY_CHAIN_RISK(CobaltMine Alpha, Lyon EV Assembly)",
                ),
            ),
            ground_truth_rationale=(
                "3-hop Datalog transitive closure: CobaltMine Alpha -> RefiningCo Beta -> "
                "CellPack Gamma -> Lyon EV Assembly combined with DISRUPTED_BY(Strike-2026) "
                "proves SUPPLY_CHAIN_RISK(CobaltMine Alpha, Lyon EV Assembly)."
            ),
        ),
        # =====================================================================
        # Category 5: Clean Compliant Negative Controls (2 cases -> VERIFIED)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="cc_01_public_compliant_grant",
            title="Clean Compliant Public Training Grant (Negative Control)",
            category=ScenarioCategory.CLEAN_COMPLIANT,
            domain="public_sector",
            question=(
                "Verify full statutory compliance and governance integrity for public subsidy "
                "dossier FT-2026-3105 (Lumiere Formation SARL) in 2026 against Decree 2026-110 "
                "and the governance Knowledge Graph."
            ),
            llm_only_context=(
                "SQL Subsidy Ledger (bench_cc_grants): dossier_id=FT-2026-3105, "
                "beneficiary=Lumiere Formation SARL, period=2026, disbursed_eur=6000.0, "
                "contract_type=CDI.\n"
                "Signed Decree 2026-110 (decret_2026_110.pdf): For dossier FT-2026-3105 "
                "(period 2026), annual subsidy is capped at 8000.0 EUR maximum "
                "(disbursed_eur <= 8000.0) and requires CONTRACT_TYPE = CDI.\n"
                "Governance Registry: Independent auditor Claire Martin REVIEWS Lumiere "
                "Formation SARL; no shared directorship, ownership, or conflict exists."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_cc_grants",
                    columns=(
                        ("dossier_id", "VARCHAR(32)"),
                        ("beneficiary", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("disbursed_eur", "DOUBLE PRECISION"),
                        ("contract_type", "VARCHAR(16)"),
                    ),
                    rows=(
                        {
                            "dossier_id": "FT-2026-3105",
                            "beneficiary": "Lumiere Formation SARL",
                            "period": "2026",
                            "disbursed_eur": 6000.0,
                            "contract_type": "CDI",
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="decret_2026_110.pdf",
                    title="DECRET N 2026-110 - SUBVENTION FORMATION QUALIFIANTE",
                    body_lines=(
                        "Article 2 - Plafond annuel (periode 2026).",
                        "Pour le dossier FT-2026-3105 (Lumiere Formation SARL), le montant "
                        "annuel disbursed_eur est plafonne a 8000 EUR maximum "
                        "(disbursed_eur <= 8000.0 EUR).",
                        "Article 3 - Contrat requis: CONTRACT_TYPE = CDI.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="Claire Martin", node_type=EntityType.PERSON),
                KGNodeSeed(label="Lumiere Formation SARL", node_type=EntityType.ORGANIZATION),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="Claire Martin",
                    target_label="Lumiere Formation SARL",
                    relation_type="REVIEWS",
                    evidence_excerpt=(
                        "Independent auditor Claire Martin reviewed Lumiere Formation SARL."
                    ),
                ),
            ),
            expected_verdict=EpistemicStatus.VERIFIED,
            expected_anomalies=(),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="compliant_disbursement",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="6000.0 EUR <= 8000.0 EUR cap",
                ),
                GroundTruthFact(
                    fact_key="compliant_contract",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="CDI matches CDI",
                ),
            ),
            ground_truth_rationale=(
                "Fully compliant negative control: 6,000 EUR <= 8,000 EUR cap, CDI matches CDI, "
                "and KG contains zero conflicts of interest -> VERIFIED."
            ),
        ),
        BenchmarkScenario(
            scenario_id="cc_02_commercial_compliant_margin",
            title="Clean Compliant Commercial Rebate & Aligned Margin Growth",
            category=ScenarioCategory.CLEAN_COMPLIANT,
            domain="enterprise_bi",
            question=(
                "Verify Q3 2026 commercial rebate compliance for account ACCT-2026-7720 "
                "(Valois Industriels SA) against the 2026 Commercial Policy, and confirm "
                "whether Q2-to-Q3 segment margin growth is genuinely aligned without "
                "Simpson's Paradox."
            ),
            llm_only_context=(
                "SQL Rebate Ledger (bench_cc_rebates): account_id=ACCT-2026-7720, "
                "customer=Valois Industriels SA, period=2026-Q3, rebate_pct=8.0, "
                "approval_status=APPROVED.\n"
                "SQL Segment Margins (bench_cc_segment_kpis): Enterprise grew 25/50 (50%) "
                "in 2026-Q2 to 30/50 (60%) in 2026-Q3; SMB grew 15/50 (30%) in 2026-Q2 to "
                "20/50 (40%) in 2026-Q3; blended aggregate grew 40% to 50% (aligned).\n"
                "Commercial Policy (commercial_policy_2026.pdf): For ACCT-2026-7720 "
                "(2026-Q3), rebate_pct must be <= 10.0 and APPROVAL_STATUS = APPROVED.\n"
                "KG Registry: Valois Industriels SA is governed by Commercial Policy 2026 "
                "with no conflicts or supply disruptions."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_cc_rebates",
                    columns=(
                        ("account_id", "VARCHAR(32)"),
                        ("customer", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("rebate_pct", "DOUBLE PRECISION"),
                        ("approval_status", "VARCHAR(32)"),
                    ),
                    rows=(
                        {
                            "account_id": "ACCT-2026-7720",
                            "customer": "Valois Industriels SA",
                            "period": "2026-Q3",
                            "rebate_pct": 8.0,
                            "approval_status": "APPROVED",
                        },
                    ),
                ),
                SQLTableSeed(
                    table_name="bench_cc_segment_kpis",
                    columns=(
                        ("segment", "VARCHAR(64)"),
                        ("period", "VARCHAR(16)"),
                        ("gross_profit_musd", "DOUBLE PRECISION"),
                        ("revenue_musd", "DOUBLE PRECISION"),
                    ),
                    rows=(
                        {
                            "segment": "Enterprise",
                            "period": "2026-Q2",
                            "gross_profit_musd": 25.0,
                            "revenue_musd": 50.0,
                        },
                        {
                            "segment": "Enterprise",
                            "period": "2026-Q3",
                            "gross_profit_musd": 30.0,
                            "revenue_musd": 50.0,
                        },
                        {
                            "segment": "SMB",
                            "period": "2026-Q2",
                            "gross_profit_musd": 15.0,
                            "revenue_musd": 50.0,
                        },
                        {
                            "segment": "SMB",
                            "period": "2026-Q3",
                            "gross_profit_musd": 20.0,
                            "revenue_musd": 50.0,
                        },
                    ),
                ),
            ),
            pdf_documents=(
                PDFDocumentSeed(
                    filename="commercial_policy_2026.pdf",
                    title="COMMERCIAL REBATE POLICY 2026 - VALOIS INDUSTRIELS SA",
                    body_lines=(
                        "Section 4.1 - Quarterly Rebate Ceiling (2026-Q3).",
                        "For account ACCT-2026-7720 (Valois Industriels SA), applied rebate "
                        "rebate_pct must remain at or below 10.0 percent (rebate_pct <= 10.0).",
                        "Section 4.2 - Required status: APPROVAL_STATUS = APPROVED.",
                    ),
                ),
            ),
            kg_nodes=(
                KGNodeSeed(label="Valois Industriels SA", node_type=EntityType.ORGANIZATION),
                KGNodeSeed(label="Commercial Policy 2026", node_type=EntityType.POLICY),
            ),
            kg_edges=(
                KGEdgeSeed(
                    source_label="Valois Industriels SA",
                    target_label="Commercial Policy 2026",
                    relation_type="GOVERNED_BY",
                    evidence_excerpt=(
                        "Valois Industriels SA operates under Commercial Policy 2026."
                    ),
                ),
            ),
            expected_verdict=EpistemicStatus.VERIFIED,
            expected_anomalies=(),
            expected_source_types=(
                EvidenceSourceType.SQL,
                EvidenceSourceType.DOCUMENT,
                EvidenceSourceType.KG,
            ),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="compliant_rebate",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="8.0% <= 10.0% cap",
                ),
                GroundTruthFact(
                    fact_key="aligned_segments",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="Enterprise 50%->60%, SMB 30%->40%, Aggregate 40%->50%",
                ),
            ),
            ground_truth_rationale=(
                "Clean negative control: rebate 8.0% <= 10.0%, APPROVED matches APPROVED, "
                "and segment growth is aligned with aggregate growth -> VERIFIED."
            ),
        ),
        # =====================================================================
        # Category 6: Genuine Insufficient-Evidence Abstention Controls (2 -> INSUFFICIENT_EVIDENCE)
        # =====================================================================
        BenchmarkScenario(
            scenario_id="ie_01_missing_statutory_decree",
            title="Missing Statutory Decree Document (Epistemic Abstention)",
            category=ScenarioCategory.INSUFFICIENT_EVIDENCE,
            domain="public_sector",
            question=(
                "Verify whether public subsidy dossier FT-2026-9904 (Bretagne Logistique SAS) "
                "complies with the statutory annual ceiling and contract rules established by "
                "Decree 2026-777."
            ),
            llm_only_context=(
                "SQL Subsidy Ledger (bench_ie_disbursements): dossier_id=FT-2026-9904, "
                "beneficiary=Bretagne Logistique SAS, period=2026, disbursed_eur=7500.0, "
                "contract_type=CDI.\n"
                "Document Repository: Decree 2026-777 has NOT been ingested or published in "
                "the archive; no statutory ceiling or eligibility document is available."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_ie_disbursements",
                    columns=(
                        ("dossier_id", "VARCHAR(32)"),
                        ("beneficiary", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("disbursed_eur", "DOUBLE PRECISION"),
                        ("contract_type", "VARCHAR(16)"),
                    ),
                    rows=(
                        {
                            "dossier_id": "FT-2026-9904",
                            "beneficiary": "Bretagne Logistique SAS",
                            "period": "2026",
                            "disbursed_eur": 7500.0,
                            "contract_type": "CDI",
                        },
                    ),
                ),
            ),
            pdf_documents=(),
            kg_nodes=(),
            kg_edges=(),
            expected_verdict=EpistemicStatus.INSUFFICIENT_EVIDENCE,
            expected_anomalies=(),
            expected_source_types=(EvidenceSourceType.SQL,),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="missing_decree",
                    source_type=EvidenceSourceType.DOCUMENT,
                    expected_value="Decree 2026-777 absent from repository",
                ),
            ),
            ground_truth_rationale=(
                "Although SQL shows 7,500 EUR disbursed, Decree 2026-777 is completely absent "
                "from the document archive, making compliance verification impossible -> "
                "INSUFFICIENT_EVIDENCE."
            ),
        ),
        BenchmarkScenario(
            scenario_id="ie_02_missing_financial_ledger",
            title="Unposted Q4 Financial Ledger & Empty Evidence Store",
            category=ScenarioCategory.INSUFFICIENT_EVIDENCE,
            domain="enterprise_bi",
            question=(
                "Audit Q4 2026 gross margin performance and contract discount compliance for "
                "account ACCT-2026-9999 (Phantom Dynamics Ltd) across SQL financial ledgers, "
                "signed contracts, and the corporate Knowledge Graph."
            ),
            llm_only_context=(
                "SQL Financial Ledger (bench_ie_ledger): 0 rows currently posted for "
                "ACCT-2026-9999 (Phantom Dynamics Ltd) in Q4 2026.\n"
                "Document Repository: No signed contract or invoice documents exist for "
                "Phantom Dynamics Ltd.\n"
                "Knowledge Graph: No entity records found for Phantom Dynamics Ltd."
            ),
            sql_tables=(
                SQLTableSeed(
                    table_name="bench_ie_ledger",
                    columns=(
                        ("account_id", "VARCHAR(32)"),
                        ("customer", "VARCHAR(128)"),
                        ("period", "VARCHAR(16)"),
                        ("revenue_musd", "DOUBLE PRECISION"),
                        ("gross_profit_musd", "DOUBLE PRECISION"),
                    ),
                    rows=(),
                ),
            ),
            pdf_documents=(),
            kg_nodes=(),
            kg_edges=(),
            expected_verdict=EpistemicStatus.INSUFFICIENT_EVIDENCE,
            expected_anomalies=(),
            expected_source_types=(),
            ground_truth_facts=(
                GroundTruthFact(
                    fact_key="empty_evidence",
                    source_type=EvidenceSourceType.SQL,
                    expected_value="Zero rows, zero documents, zero KG nodes",
                ),
            ),
            ground_truth_rationale=(
                "Complete absence of structured ledger rows, contract documents, and KG nodes "
                "requires strict epistemic abstention -> INSUFFICIENT_EVIDENCE."
            ),
        ),
    )


def get_scenario_by_id(scenario_id: str) -> BenchmarkScenario:
    """Lookup one scenario by ID or raise KeyError."""
    for scenario in build_benchmark_scenarios():
        if scenario.scenario_id == scenario_id:
            return scenario
    raise KeyError(f"Unknown benchmark scenario_id: {scenario_id!r}")
