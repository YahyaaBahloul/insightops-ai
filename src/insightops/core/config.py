"""Typed runtime configuration for InsightOps AI."""

from enum import StrEnum
from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnvironment(StrEnum):
    """Supported application execution environments."""

    LOCAL = "local"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    """Supported logging verbosity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(StrEnum):
    """Supported structured log output formats."""

    CONSOLE = "console"
    JSON = "json"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="INSIGHTOPS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    app_name: str = Field(default="InsightOps AI", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    app_env: AppEnvironment = AppEnvironment.LOCAL
    debug: bool = False
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = Field(default="/api/v1", pattern=r"^/.+")
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    ablation_summary_path: str = Field(
        default="docs/experiments/m6_ablation_summary.json",
        min_length=1,
        max_length=512,
    )

    log_level: LogLevel = LogLevel.INFO
    log_format: LogFormat = LogFormat.CONSOLE

    memory_warn_available_mib: int = Field(default=1024, ge=64, le=65536)
    swap_warn_used_mib: int = Field(default=9216, ge=256, le=131072)
    swap_warn_percent: float = Field(default=85.0, ge=1.0, le=100.0)

    api_key: SecretStr | None = None

    database_url: SecretStr = Field(
        default=SecretStr(
            "postgresql+asyncpg://insightops:insightops_dev@127.0.0.1:5432/insightops"
        ),
    )
    database_readonly_url: SecretStr = Field(
        default=SecretStr(
            "postgresql+asyncpg://insightops_ro:insightops_ro_dev@127.0.0.1:5432/insightops"
        ),
    )
    database_pool_size: int = Field(default=5, ge=1, le=50)
    database_max_overflow: int = Field(default=5, ge=0, le=50)
    database_echo: bool = False

    qdrant_url: str = Field(default="http://127.0.0.1:6333", pattern=r"^https?://.+")
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_prefix: str = Field(
        default="insightops",
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )

    ollama_base_url: str = Field(default="http://127.0.0.1:11434", pattern=r"^https?://.+")
    ollama_model: str = Field(default="qwen3.5:4b", min_length=1, max_length=256)
    ollama_num_ctx: int = Field(default=8192, ge=512, le=131072)
    ollama_num_predict: int | None = Field(default=None, ge=1, le=32768)
    ollama_keep_alive: str = Field(default="5m", min_length=1, max_length=32)
    ollama_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    ollama_enable_thinking: bool = False

    mlflow_tracking_uri: str = Field(
        default="sqlite:///./mlruns.db",
        min_length=1,
        max_length=512,
    )

    readiness_probe_timeout_seconds: float = Field(default=2.0, gt=0.0, le=30.0)

    @model_validator(mode="after")
    def _validate_environment_invariants(self) -> Self:
        """Prevent unsafe debug configuration in production and validate asyncpg DSNs."""
        if self.app_env == AppEnvironment.PRODUCTION and self.debug:
            raise ValueError("debug mode must be disabled when app_env is production")
        if not self.database_url.get_secret_value().startswith("postgresql+asyncpg://"):
            raise ValueError("database_url must use the postgresql+asyncpg:// scheme")
        if not self.database_readonly_url.get_secret_value().startswith("postgresql+asyncpg://"):
            raise ValueError("database_readonly_url must use the postgresql+asyncpg:// scheme")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
