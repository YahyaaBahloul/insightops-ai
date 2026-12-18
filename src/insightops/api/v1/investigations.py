"""Investigation REST API endpoints for running and retrieving neuro-symbolic audits."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from insightops.api.dependencies import get_db_session, get_orchestrator
from insightops.core.logging import get_request_id
from insightops.domain.epistemic import EpistemicStatus
from insightops.orchestration import InvestigationOrchestrator, InvestigationReport
from insightops.persistence import InvestigationRepository

router = APIRouter(prefix="/investigations", tags=["investigations"])


class CreateInvestigationRequest(BaseModel):
    """Request payload launching a bounded neuro-symbolic investigation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=3, max_length=4000)
    scope: dict[str, Any] = Field(default_factory=dict)
    max_iterations: int = Field(default=4, ge=1, le=12)


class InvestigationSummaryItem(BaseModel):
    """Compact persisted investigation entry returned by GET /api/v1/investigations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    investigation_id: UUID
    question: str
    status: str
    final_verdict: EpistemicStatus
    executive_summary: str = ""
    iterations_used: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=4, ge=1)
    contradiction_count: int = Field(default=0, ge=0)
    counterexample_count: int = Field(default=0, ge=0)
    evidence_count: int = Field(default=0, ge=0)
    created_at: datetime
    completed_at: datetime


class InvestigationListResponse(BaseModel):
    """Paginated list of recent persisted investigations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[InvestigationSummaryItem]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


@router.get(
    "",
    response_model=InvestigationListResponse,
    summary="List recent persisted investigations (newest first)",
)
async def list_investigations(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> InvestigationListResponse:
    """Return a paginated list of persisted investigation summaries from PostgreSQL."""
    repo = InvestigationRepository(session)
    raw_items, total = await repo.list_investigations(limit=limit, offset=offset)
    items = [InvestigationSummaryItem.model_validate(item) for item in raw_items]
    return InvestigationListResponse(items=items, total=total, limit=limit, offset=offset)


@router.post(
    "",
    response_model=InvestigationReport,
    status_code=status.HTTP_201_CREATED,
    summary="Run a neuro-symbolic investigation and persist its audit trail",
)
async def create_investigation(
    payload: CreateInvestigationRequest,
    orchestrator: Annotated[InvestigationOrchestrator, Depends(get_orchestrator)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> InvestigationReport:
    """Execute Detective -> Judge -> Synthesis workflow, persist to Postgres, and return report."""
    report = await orchestrator.run(
        payload.question,
        scope=payload.scope,
        max_iterations=payload.max_iterations,
    )
    repo = InvestigationRepository(session)
    await repo.save_investigation(report, request_id=get_request_id())
    await session.commit()
    return report


@router.get(
    "/{investigation_id}",
    response_model=InvestigationReport,
    summary="Fetch a persisted investigation report and full step trace",
)
async def get_investigation(
    investigation_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> InvestigationReport:
    """Retrieve a previously persisted InvestigationReport by UUID."""
    repo = InvestigationRepository(session)
    payload = await repo.get_investigation_payload(investigation_id)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Investigation {investigation_id} not found.",
        )
    return InvestigationReport.model_validate(payload)
