"""Provider-agnostic LLM protocol, typed messages, usage telemetry, and structured envelopes."""

from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from insightops.core.errors import InsightOpsError

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMMessage(BaseModel):
    """Immutable chat message passed to any ModelProvider implementation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMUsage(BaseModel):
    """Exact per-call inference telemetry returned by a ModelProvider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(min_length=1)
    thinking_enabled: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    json_valid: bool = True


class LLMResponse(BaseModel):
    """Unstructured text generation response with optional thinking trace and telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str
    thinking: str | None = None
    usage: LLMUsage
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class StructuredResponse[T: BaseModel](BaseModel):
    """Schema-validated structured generation response carrying exact inference telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parsed: T
    raw_text: str
    thinking: str | None = None
    usage: LLMUsage


class StructuredOutputError(InsightOpsError):
    """Raised when structured output fails Pydantic validation after all bounded retries."""

    def __init__(
        self,
        message: str,
        *,
        model_name: str,
        retry_count: int,
        last_raw_text: str,
        validation_errors: list[dict[str, Any]] | str,
        usage: LLMUsage | None = None,
    ) -> None:
        self.model_name = model_name
        self.retry_count = retry_count
        self.last_raw_text = last_raw_text
        self.validation_errors = validation_errors
        self.usage = usage
        super().__init__(
            message,
            code="STRUCTURED_OUTPUT_ERROR",
            status_code=422,
            details={
                "model_name": model_name,
                "retry_count": retry_count,
                "validation_errors": validation_errors,
            },
        )


@runtime_checkable
class ModelProvider(Protocol):
    """Provider-agnostic interface for local or remote LLM text and structured generation."""

    @property
    def model_name(self) -> str:
        """Return the default configured model identifier."""
        ...

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a plain-text chat completion."""
        ...

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        response_schema: type[SchemaT],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
        max_retries: int = 2,
    ) -> StructuredResponse[SchemaT]:
        """Generate a grammar-constrained, Pydantic-validated structured response."""
        ...

    async def flush_model(self, *, model: str | None = None) -> None:
        """Explicitly evict the model from local memory (e.g. Ollama keep_alive=0)."""
        ...

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        """Return `(healthy, detail)` indicating whether the LLM backend is reachable."""
        ...

    async def close(self) -> None:
        """Release underlying HTTP/network resources."""
        ...
