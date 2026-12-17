"""Live integration smoke test against local Ollama (skipped cleanly when Ollama is stopped)."""

import pytest
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.config import AppEnvironment, Settings
from insightops.intelligence.llm import LLMMessage, OllamaModelProvider

pytestmark = pytest.mark.ollama


class _QuickMarginFact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    region: str = Field(min_length=2)
    margin_delta_bps: int


async def test_ollama_live_structured_extraction_and_flush() -> None:
    """Verify structured JSON extraction and keep_alive=0 flush against a live local model."""
    settings = Settings(_env_file=None, app_env=AppEnvironment.TEST)
    provider = OllamaModelProvider.from_settings(settings)
    try:
        healthy, detail = await provider.check_health(timeout_seconds=2.0)
        if not healthy:
            pytest.skip(f"Local Ollama server not running: {detail}")

        available_models = await provider.list_models(timeout_seconds=2.0)
        if not available_models:
            pytest.skip("Local Ollama server has no pulled models.")

        target_model = (
            settings.ollama_model
            if settings.ollama_model in available_models
            else available_models[0]
        )

        result = await provider.generate_structured(
            [
                LLMMessage(
                    role="system",
                    content="Extract the region and margin delta in basis points as strict JSON.",
                ),
                LLMMessage(
                    role="user",
                    content="In Q3 2026, EMEA gross margin declined by -210 bps due to freight.",
                ),
            ],
            _QuickMarginFact,
            model=target_model,
            enable_thinking=False,
            max_retries=2,
        )
        assert result.usage.json_valid is True
        assert result.usage.latency_ms > 0.0
        assert result.parsed.region.upper() == "EMEA"
        assert abs(result.parsed.margin_delta_bps) == 210

        await provider.flush_model(model=target_model)
    finally:
        await provider.close()
