"""Async repository persisting completed investigations and append-only step audit logs."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from insightops.domain.epistemic import EpistemicStatus
from insightops.persistence.models import AuditLogRecord, InvestigationRecord


class _TraceStepLike(Protocol):
    @property
    def step_index(self) -> int: ...
    @property
    def iteration(self) -> int: ...
    @property
    def node(self) -> str: ...
    @property
    def actor(self) -> str: ...
    @property
    def action(self) -> str: ...
    @property
    def summary(self) -> str: ...
    @property
    def details(self) -> dict[str, Any]: ...
    @property
    def timestamp(self) -> datetime: ...


class _InvestigationReportLike(Protocol):
    @property
    def investigation_id(self) -> UUID: ...
    @property
    def question(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def final_verdict(self) -> EpistemicStatus: ...
    @property
    def executive_summary(self) -> str: ...
    @property
    def trace_steps(self) -> Sequence[_TraceStepLike]: ...
    @property
    def created_at(self) -> datetime: ...
    def model_dump(self, *, mode: str = "json") -> dict[str, Any]: ...


class InvestigationRepository:
    """Persists completed neuro-symbolic investigations and append-only step audit trails."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_investigation(
        self,
        report: _InvestigationReportLike,
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist an InvestigationReport into `investigations` and its steps into `audit_logs`."""
        now = datetime.now(UTC)
        payload = report.model_dump(mode="json")

        existing = (
            await self._session.execute(
                select(InvestigationRecord).where(InvestigationRecord.id == report.investigation_id)
            )
        ).scalar_one_or_none()

        if existing is not None:
            existing.question = report.question
            existing.status = report.status
            existing.epistemic_status = report.final_verdict.value
            existing.summary = report.executive_summary
            existing.payload = payload
            existing.updated_at = now
        else:
            self._session.add(
                InvestigationRecord(
                    id=report.investigation_id,
                    question=report.question,
                    status=report.status,
                    epistemic_status=report.final_verdict.value,
                    summary=report.executive_summary,
                    payload=payload,
                    created_at=report.created_at,
                    updated_at=now,
                )
            )

        await self._session.flush()

        for step in report.trace_steps:
            self._session.add(
                AuditLogRecord(
                    id=uuid4(),
                    investigation_id=report.investigation_id,
                    request_id=request_id,
                    actor=step.actor,
                    action=step.action,
                    resource_type=step.node,
                    resource_id=str(report.investigation_id),
                    details={
                        "step_index": step.step_index,
                        "iteration": step.iteration,
                        "summary": step.summary,
                        **step.details,
                    },
                    created_at=step.timestamp,
                )
            )

        await self._session.flush()
        return payload

    async def get_investigation_payload(self, investigation_id: UUID) -> dict[str, Any] | None:
        """Retrieve a persisted InvestigationReport JSON payload by UUID."""
        stmt = select(InvestigationRecord).where(InvestigationRecord.id == investigation_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        if record is None:
            return None
        return dict(record.payload)

    async def list_investigations(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List recent persisted investigations ordered newest-first with total count."""
        total = int(
            (await self._session.execute(select(func.count(InvestigationRecord.id)))).scalar_one()
        )
        stmt = (
            select(InvestigationRecord)
            .order_by(InvestigationRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        records = (await self._session.execute(stmt)).scalars().all()
        items: list[dict[str, Any]] = []
        for rec in records:
            payload = rec.payload if isinstance(rec.payload, dict) else {}
            items.append(
                {
                    "investigation_id": rec.id,
                    "question": rec.question,
                    "status": rec.status,
                    "final_verdict": rec.epistemic_status,
                    "executive_summary": rec.summary or str(payload.get("executive_summary", "")),
                    "iterations_used": int(payload.get("iterations_used", 0)),
                    "max_iterations": int(payload.get("max_iterations", 4)),
                    "contradiction_count": len(payload.get("contradictions", [])),
                    "counterexample_count": len(payload.get("counterexamples", [])),
                    "evidence_count": len(payload.get("evidence_refs", [])),
                    "created_at": rec.created_at,
                    "completed_at": payload.get("completed_at") or rec.updated_at,
                }
            )
        return items, total

    async def list_audit_logs(self, investigation_id: UUID) -> list[dict[str, Any]]:
        """List append-only audit log entries for an investigation ordered chronologically."""
        stmt = (
            select(AuditLogRecord)
            .where(AuditLogRecord.investigation_id == investigation_id)
            .order_by(AuditLogRecord.created_at.asc())
        )
        records = (await self._session.execute(stmt)).scalars().all()
        return [
            {
                "id": str(rec.id),
                "investigation_id": str(rec.investigation_id),
                "request_id": rec.request_id,
                "actor": rec.actor,
                "action": rec.action,
                "resource_type": rec.resource_type,
                "details": dict(rec.details),
                "created_at": rec.created_at.isoformat(),
            }
            for rec in records
        ]
