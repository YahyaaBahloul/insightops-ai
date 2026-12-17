"""Unit tests for OllamaModelProvider, Semaphore(1), JSON retries, think mode, and Docling hook."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.config import AppEnvironment, Settings
from insightops.core.errors import ServiceUnavailableError
from insightops.domain.ingestion import ParserTier
from insightops.intelligence.llm import (
    LLMMessage,
    ModelProvider,
    OllamaModelProvider,
    StructuredOutputError,
    create_docling_parser_with_flush,
)


class _InvoiceExtraction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vendor: str = Field(min_length=1)
    amount_eur: float = Field(gt=0.0)


def _ollama_chat_response(
    content: str,
    *,
    thinking: str | None = None,
    prompt_eval_count: int = 40,
    eval_count: int = 20,
    eval_duration: int = 500_000_000,
    total_duration: int = 800_000_000,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return {
        "model": "qwen3.5:4b",
        "message": message,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "eval_duration": eval_duration,
        "total_duration": total_duration,
    }


async def test_generate_text_forwards_think_flag_and_computes_exact_telemetry() -> None:
    """generate_text forwards native `think`, `num_ctx`, `keep_alive`, and computes TPS/latency."""
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_ollama_chat_response(
                "Gross margin fell due to EMEA freight.",
                thinking="Step 1: check EMEA freight.",
                prompt_eval_count=120,
                eval_count=30,
                eval_duration=600_000_000,  # 0.6s -> 50.0 tok/s
                total_duration=950_000_000,  # 950ms
            ),
        )

    settings = Settings(
        _env_file=None,
        app_env=AppEnvironment.TEST,
        ollama_model="nanbeige/Nanbeige4.3-3B:q4_k_m",
        ollama_num_ctx=8192,
        ollama_num_predict=512,
        ollama_enable_thinking=False,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaModelProvider.from_settings(settings, client=client)
        assert isinstance(provider, ModelProvider)
        assert provider.model_name == "nanbeige/Nanbeige4.3-3B:q4_k_m"
        assert provider.num_ctx == 8192
        assert provider.num_predict == 512
        assert provider.enable_thinking is False

        resp = await provider.generate_text(
            [LLMMessage(role="user", content="Explain Q3 margin drop.")],
            enable_thinking=True,
            max_tokens=256,
            temperature=0.2,
        )
        # Without explicit max_tokens, falls back to provider.num_predict (512)
        await provider.generate_text(
            [LLMMessage(role="user", content="Default token cap check.")],
        )

    assert len(captured_payloads) == 2
    assert captured_payloads[1]["options"]["num_predict"] == 512
    sent = captured_payloads[0]
    assert sent["model"] == "nanbeige/Nanbeige4.3-3B:q4_k_m"
    assert sent["stream"] is False
    assert sent["think"] is True
    assert sent["keep_alive"] == "5m"
    assert sent["options"] == {"num_ctx": 8192, "temperature": 0.2, "num_predict": 256}

    assert resp.content == "Gross margin fell due to EMEA freight."
    assert resp.thinking == "Step 1: check EMEA freight."
    assert resp.usage.model_name == "nanbeige/Nanbeige4.3-3B:q4_k_m"
    assert resp.usage.thinking_enabled is True
    assert resp.usage.prompt_tokens == 120
    assert resp.usage.completion_tokens == 30
    assert resp.usage.total_tokens == 150
    assert resp.usage.latency_ms == pytest.approx(950.0)
    assert resp.usage.tokens_per_sec == pytest.approx(50.0)
    assert resp.usage.retry_count == 0
    assert resp.usage.json_valid is True


async def test_generate_structured_first_try_and_fenced_json() -> None:
    """generate_structured sends JSON schema in `format` and parses fenced JSON cleanly."""
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_ollama_chat_response('```json\n{"vendor": "Acme SAS", "amount_eur": 420.5}\n```'),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaModelProvider(client=client)
        result = await provider.generate_structured(
            [LLMMessage(role="user", content="Extract invoice fields.")],
            _InvoiceExtraction,
        )

    assert result.parsed == _InvoiceExtraction(vendor="Acme SAS", amount_eur=420.5)
    assert result.usage.retry_count == 0
    assert result.usage.json_valid is True
    assert captured_payloads[0]["format"] == _InvoiceExtraction.model_json_schema()
    assert captured_payloads[0]["think"] is False


async def test_generate_structured_recovers_with_pydantic_feedback_retry() -> None:
    """Invalid JSON triggers bounded retry passing exact Pydantic error details back."""
    captured_payloads: list[dict[str, Any]] = []
    responses = [
        # Attempt 0: amount_eur violates gt=0.0
        _ollama_chat_response(
            '{"vendor": "Hexagone", "amount_eur": -50.0}',
            prompt_eval_count=30,
            eval_count=10,
            eval_duration=200_000_000,
            total_duration=300_000_000,
        ),
        # Attempt 1: corrected valid JSON
        _ollama_chat_response(
            '{"vendor": "Hexagone", "amount_eur": 1250.0}',
            prompt_eval_count=55,
            eval_count=15,
            eval_duration=300_000_000,
            total_duration=450_000_000,
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        idx = len(captured_payloads)
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=responses[idx])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaModelProvider(client=client)
        result = await provider.generate_structured(
            [LLMMessage(role="user", content="Extract invoice.")],
            _InvoiceExtraction,
            max_retries=2,
        )

    assert len(captured_payloads) == 2
    retry_messages = captured_payloads[1]["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-1]["role"] == "user"
    assert "amount_eur" in retry_messages[-1]["content"]
    assert "greater_than" in retry_messages[-1]["content"]

    assert result.parsed == _InvoiceExtraction(vendor="Hexagone", amount_eur=1250.0)
    assert result.usage.retry_count == 1
    assert result.usage.json_valid is True
    assert result.usage.prompt_tokens == 85
    assert result.usage.completion_tokens == 25
    assert result.usage.latency_ms == pytest.approx(750.0)
    assert result.usage.tokens_per_sec == pytest.approx(50.0)


async def test_generate_structured_raises_structured_output_error_when_retries_exhausted() -> None:
    """Exhausting max_retries raises StructuredOutputError with telemetry and error details."""
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json=_ollama_chat_response('{"vendor": ""}'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaModelProvider(client=client)
        with pytest.raises(StructuredOutputError) as exc_info:
            await provider.generate_structured(
                [LLMMessage(role="user", content="Extract invoice.")],
                _InvoiceExtraction,
                max_retries=1,
            )

    err = exc_info.value
    assert call_count == 2  # 1 initial + 1 retry
    assert err.code == "STRUCTURED_OUTPUT_ERROR"
    assert err.retry_count == 1
    assert err.usage is not None
    assert err.usage.json_valid is False
    assert isinstance(err.validation_errors, list) and len(err.validation_errors) >= 1

    with pytest.raises(ValueError, match="max_retries"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client2:
            await OllamaModelProvider(client=client2).generate_structured(
                [LLMMessage(role="user", content="hi")],
                _InvoiceExtraction,
                max_retries=-1,
            )


async def test_semaphore_serializes_concurrent_inference_calls() -> None:
    """asyncio.Semaphore(1) prevents concurrent Ollama calls from overlapping."""
    in_flight = 0
    max_in_flight = 0

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.04)
        in_flight -= 1
        return httpx.Response(200, json=_ollama_chat_response("ok"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as client:
        provider = OllamaModelProvider(client=client)
        results = await asyncio.gather(
            provider.generate_text([LLMMessage(role="user", content="call 1")]),
            provider.generate_text([LLMMessage(role="user", content="call 2")]),
            provider.generate_text([LLMMessage(role="user", content="call 3")]),
        )

    assert len(results) == 3
    assert max_in_flight == 1


async def test_flush_model_and_docling_before_parse_hook_wiring(tmp_path: Path) -> None:
    """create_docling_parser_with_flush flushes Ollama (keep_alive=0) strictly before Docling."""
    events: list[str] = []
    flush_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        flush_payloads.append(body)
        events.append(f"ollama_flush:keep_alive={body.get('keep_alive')}")
        return httpx.Response(200, json={"done": True})

    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((72, 72), "Scanned OCR sample")
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    class _FakeDoc:
        def export_to_markdown(self) -> str:
            return "# OCR Output\n\nVerified text."

    class _FakeConverter:
        def convert(self, path_str: str) -> SimpleNamespace:
            events.append("docling_convert")
            return SimpleNamespace(document=_FakeDoc())

    def factory() -> _FakeConverter:
        events.append("docling_factory")
        return _FakeConverter()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaModelProvider(model_name="qwen3.5:4b", client=client)
        docling_parser = create_docling_parser_with_flush(provider, converter_factory=factory)
        parsed = await docling_parser.parse(pdf_path)

    assert parsed.parser_tier == ParserTier.DEEP
    assert events == [
        "ollama_flush:keep_alive=0",
        "docling_factory",
        "docling_convert",
    ]
    assert flush_payloads[0] == {
        "model": "qwen3.5:4b",
        "messages": [],
        "keep_alive": 0,
        "stream": False,
    }


async def test_ollama_health_check_and_transport_error_paths() -> None:
    """Health checks, 404 flush, HTTP errors, and transport failures return clean diagnostics."""

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3.5:4b"}, {"name": "nanbeige:3b"}]},
            )
        return httpx.Response(404, text="model not loaded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        provider = OllamaModelProvider(client=client)
        healthy, detail = await provider.check_health()
        assert healthy is True
        assert "2 local models" in detail
        # 404 on flush is treated as already-evicted no-op
        await provider.flush_model()

    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(500, text="internal ollama error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as client:
        provider = OllamaModelProvider(client=client)
        healthy, detail = await provider.check_health()
        assert healthy is False
        assert "unreachable" in detail.lower()

        with pytest.raises(ServiceUnavailableError, match="HTTP 500"):
            await provider.generate_text([LLMMessage(role="user", content="hello")])

        with pytest.raises(ServiceUnavailableError, match="HTTP 500"):
            await provider.flush_model()

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_err_handler)) as client:
        provider = OllamaModelProvider(client=client)
        with pytest.raises(ServiceUnavailableError, match="Ollama request failed"):
            await provider.generate_text([LLMMessage(role="user", content="hello")])
        with pytest.raises(ServiceUnavailableError, match="Failed to flush"):
            await provider.flush_model()

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as client:
        provider = OllamaModelProvider(client=client)
        with pytest.raises(ServiceUnavailableError, match="non-JSON"):
            await provider.generate_text([LLMMessage(role="user", content="hello")])
