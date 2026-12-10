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


def test_secret_str_is_masked_in_repr_and_str() -> None:
    """Sensitive credentials wrapped in SecretStr are masked in representations."""
    secret_value = "super-secret-token-12345"
    settings = Settings(_env_file=None, api_key=SecretStr(secret_value))

    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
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
