"""FastAPI dependency injection helpers for database and settings access."""

from collections.abc import AsyncIterator
from typing import cast

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from insightops.core.config import Settings
from insightops.orchestration import InvestigationOrchestrator
from insightops.persistence.database import DatabaseManager


def get_app_settings(request: Request) -> Settings:
    """Return the application Settings from FastAPI state."""
    return cast(Settings, request.app.state.settings)


def get_db_manager(request: Request) -> DatabaseManager:
    """Return the application DatabaseManager from FastAPI state."""
    return cast(DatabaseManager, request.app.state.db_manager)


def get_orchestrator(request: Request) -> InvestigationOrchestrator:
    """Return the application InvestigationOrchestrator from FastAPI state."""
    return cast(InvestigationOrchestrator, request.app.state.orchestrator)


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped read-write AsyncSession."""
    db_manager = get_db_manager(request)
    async with db_manager.session() as session:
        yield session


async def get_readonly_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped read-only AsyncSession."""
    db_manager = get_db_manager(request)
    async with db_manager.readonly_session() as session:
        yield session
