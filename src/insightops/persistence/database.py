"""Async SQLAlchemy 2.0 engine and session lifecycle management."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from insightops.core.config import Settings


class DatabaseManager:
    """Manages read-write and read-only asyncpg engines and session factories."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.engine: AsyncEngine = create_async_engine(
            settings.database_url.get_secret_value(),
            pool_pre_ping=True,
            pool_size=settings.database_pool_size,
            max_overflow=settings.database_max_overflow,
            echo=settings.database_echo,
        )
        self.readonly_engine: AsyncEngine = create_async_engine(
            settings.database_readonly_url.get_secret_value(),
            pool_pre_ping=True,
            pool_size=settings.database_pool_size,
            max_overflow=settings.database_max_overflow,
            echo=settings.database_echo,
        )
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            autoflush=False,
        )
        self.readonly_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.readonly_engine,
            expire_on_commit=False,
            autoflush=False,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a read-write AsyncSession."""
        async with self.session_factory() as db_session:
            yield db_session

    @asynccontextmanager
    async def readonly_session(self) -> AsyncIterator[AsyncSession]:
        """Yield a read-only AsyncSession backed by the restricted analytics role."""
        async with self.readonly_session_factory() as db_session:
            yield db_session

    async def check_health(self, timeout_seconds: float | None = None) -> tuple[bool, str]:
        """Execute a bounded SELECT 1 readiness check against PostgreSQL."""
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.readiness_probe_timeout_seconds
        )

        async def _ping() -> None:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        try:
            await asyncio.wait_for(_ping(), timeout=timeout)
        except TimeoutError:
            return False, f"PostgreSQL readiness probe timed out after {timeout:.1f}s"
        except Exception as exc:
            return False, f"PostgreSQL unavailable ({type(exc).__name__}): {exc}"
        return True, "PostgreSQL connection healthy (SELECT 1 ok)"

    async def dispose(self) -> None:
        """Close all pooled connections on both read-write and read-only engines."""
        await self.engine.dispose()
        await self.readonly_engine.dispose()
