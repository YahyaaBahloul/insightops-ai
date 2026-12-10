"""Shared fixtures isolating integration tests to dedicated Postgres DB and Qdrant prefix."""

import asyncio
import os
import subprocess
import sys

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from insightops.core.config import AppEnvironment, LogFormat, Settings

TEST_DATABASE_NAME = "insightops_test"
TEST_QDRANT_COLLECTION_PREFIX = "test_insightops"


def build_test_settings() -> Settings:
    """Build Settings targeting the dedicated insightops_test DB and Qdrant prefix."""
    base = Settings(_env_file=None, app_env=AppEnvironment.TEST, log_format=LogFormat.JSON)
    rw_url = make_url(base.database_url.get_secret_value()).set(database=TEST_DATABASE_NAME)
    ro_url = make_url(base.database_readonly_url.get_secret_value()).set(
        database=TEST_DATABASE_NAME
    )
    return base.model_copy(
        update={
            "database_url": SecretStr(rw_url.render_as_string(hide_password=False)),
            "database_readonly_url": SecretStr(ro_url.render_as_string(hide_password=False)),
            "qdrant_collection_prefix": TEST_QDRANT_COLLECTION_PREFIX,
        }
    )


def build_alembic_env(settings: Settings) -> dict[str, str]:
    """Return subprocess environment targeting the isolated test database."""
    db_url = settings.database_url.get_secret_value()
    parsed = make_url(db_url)
    assert parsed.database == TEST_DATABASE_NAME, (
        f"Refusing to run destructive Alembic command against non-test DB: {parsed.database!r}"
    )
    env = os.environ.copy()
    env["INSIGHTOPS_DATABASE_URL"] = db_url
    env["INSIGHTOPS_DATABASE_READONLY_URL"] = settings.database_readonly_url.get_secret_value()
    return env


async def _ensure_test_database_and_role(settings: Settings) -> None:
    """Ensure insightops_ro role and isolated insightops_test database exist with grants."""
    test_rw_url = make_url(settings.database_url.get_secret_value())
    ro_url = make_url(settings.database_readonly_url.get_secret_value())
    owner_user = test_rw_url.username or "insightops"
    ro_user = ro_url.username or "insightops_ro"
    ro_password = ro_url.password or "insightops_ro_dev"

    admin_url = test_rw_url.set(database="postgres")
    admin_engine = create_async_engine(
        admin_url.render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with admin_engine.connect() as conn:
            role_exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_roles WHERE rolname = :rolname"),
                    {"rolname": ro_user},
                )
            ).scalar_one_or_none()
            if role_exists is None:
                await conn.execute(text(f"CREATE ROLE {ro_user} LOGIN PASSWORD '{ro_password}'"))
            await conn.execute(text(f"ALTER ROLE {ro_user} SET default_transaction_read_only = on"))
            await conn.execute(text(f"ALTER ROLE {ro_user} SET statement_timeout = '5s'"))

            db_exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :datname"),
                    {"datname": TEST_DATABASE_NAME},
                )
            ).scalar_one_or_none()
            if db_exists is None:
                await conn.execute(text(f"CREATE DATABASE {TEST_DATABASE_NAME} OWNER {owner_user}"))
    finally:
        await admin_engine.dispose()

    test_engine = create_async_engine(
        test_rw_url.render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with test_engine.connect() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            await conn.execute(text("REVOKE CREATE ON SCHEMA public FROM PUBLIC"))
            await conn.execute(text(f"REVOKE ALL ON DATABASE {TEST_DATABASE_NAME} FROM {ro_user}"))
            await conn.execute(text(f"GRANT CONNECT ON DATABASE {TEST_DATABASE_NAME} TO {ro_user}"))
            await conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {ro_user}"))
            await conn.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {ro_user}"))
            await conn.execute(
                text(
                    f"ALTER DEFAULT PRIVILEGES FOR ROLE {owner_user} IN SCHEMA public "
                    f"GRANT SELECT ON TABLES TO {ro_user}"
                )
            )
    finally:
        await test_engine.dispose()


@pytest.fixture(scope="session")
def integration_settings() -> Settings:
    """Provision the isolated insightops_test DB and run Alembic migrations to head."""
    settings = build_test_settings()
    asyncio.run(_ensure_test_database_and_role(settings))
    upgrade = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=build_alembic_env(settings),
        capture_output=True,
        text=True,
        check=False,
    )
    assert upgrade.returncode == 0, upgrade.stderr
    return settings
