"""Unit tests for typed runtime configuration."""

import pytest
from pydantic import SecretStr, ValidationError

from insightops.core.config import AppEnvironment, LogFormat, LogLevel, Settings, get_settings


def test_settings_defaults() -> None:
    """Default configuration uses local-safe parameters."""
    settings = Settings(_env_file=None)
    assert settings.app_name == "InsightOps AI"
    assert settings.app_env == AppEnvironment.LOCAL
    assert settings.debug is False
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.log_level == LogLevel.INFO
    assert settings.log_format == LogFormat.CONSOLE
    assert settings.api_key is None
    assert settings.database_url.get_secret_value().startswith("postgresql+asyncpg://")
    assert settings.database_readonly_url.get_secret_value().startswith("postgresql+asyncpg://")
    assert settings.database_pool_size == 5
    assert settings.database_max_overflow == 5
    assert settings.database_echo is False
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.qdrant_api_key is None
    assert settings.qdrant_collection_prefix == "insightops"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen3.5:4b"
    assert settings.ollama_num_ctx == 8192
    assert settings.ollama_num_predict is None
    assert settings.ollama_keep_alive == "5m"
    assert settings.ollama_timeout_seconds == 120.0
    assert settings.ollama_enable_thinking is False
    assert settings.mlflow_tracking_uri == "sqlite:///./mlruns.db"
    assert settings.readiness_probe_timeout_seconds == 2.0


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables with INSIGHTOPS_ prefix override defaults."""
    monkeypatch.setenv("INSIGHTOPS_APP_ENV", "staging")
    monkeypatch.setenv("INSIGHTOPS_PORT", "9010")
    monkeypatch.setenv("INSIGHTOPS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("INSIGHTOPS_LOG_FORMAT", "json")
    monkeypatch.setenv("INSIGHTOPS_MEMORY_WARN_AVAILABLE_MIB", "2048")

    settings = Settings(_env_file=None)
    assert settings.app_env == AppEnvironment.STAGING
    assert settings.port == 9010
    assert settings.log_level == LogLevel.DEBUG
    assert settings.log_format == LogFormat.JSON
    assert settings.memory_warn_available_mib == 2048


def test_settings_is_frozen() -> None:
    """Settings instances are immutable after construction."""
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.port = 9999  # type: ignore[misc]


def test_settings_rejects_invalid_values() -> None:
    """Invalid ports, prefixes, thresholds, and production debug fail fast."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=70000)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_v1_prefix="api/v1")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, swap_warn_percent=150.0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env=AppEnvironment.PRODUCTION, debug=True)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url=SecretStr("postgresql://user:pass@localhost/db"))

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            database_readonly_url=SecretStr("mysql+aiomysql://user:pass@localhost/db"),
        )

    with pytest.raises(ValidationError):
        Settings(_env_file=None, qdrant_url="not-a-url")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ollama_base_url="ftp://localhost:11434")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ollama_num_ctx=128)


def test_secret_str_is_masked_in_repr_and_str() -> None:
    """Sensitive credentials wrapped in SecretStr are masked in representations."""
    secret_value = "super-secret-token-12345"
    db_secret = "postgresql+asyncpg://user:ultra-secret-db-pass@127.0.0.1:5432/insightops"
    qdrant_secret = "qdrant-secret-9876"
    settings = Settings(
        _env_file=None,
        api_key=SecretStr(secret_value),
        database_url=SecretStr(db_secret),
        qdrant_api_key=SecretStr(qdrant_secret),
    )

    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    assert "ultra-secret-db-pass" not in repr(settings)
    assert "ultra-secret-db-pass" not in str(settings)
    assert qdrant_secret not in repr(settings)
    assert qdrant_secret not in str(settings)
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == secret_value


def test_get_settings_caches_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_settings caches until cache_clear is invoked."""
    get_settings.cache_clear()
    try:
        monkeypatch.setenv("INSIGHTOPS_PORT", "8123")
        first = get_settings()
        monkeypatch.setenv("INSIGHTOPS_PORT", "8456")
        second = get_settings()
        assert first is second
        assert second.port == 8123

        get_settings.cache_clear()
        third = get_settings()
        assert third.port == 8456
    finally:
        get_settings.cache_clear()
