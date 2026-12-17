"""Local Ollama ModelProvider enforcing M1 single-slot concurrency and structured retries."""

import asyncio
import json
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from pydantic import ValidationError

from insightops.core.config import Settings
from insightops.core.errors import ServiceUnavailableError
from insightops.core.logging import get_logger
from insightops.ingestion.parsers import BeforeParseHook, DoclingParser
from insightops.intelligence.llm.protocol import (
    LLMMessage,
    LLMResponse,
    LLMUsage,
    ModelProvider,
    SchemaT,
    StructuredOutputError,
    StructuredResponse,
)

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_json_candidate(raw_text: str) -> str:
    """Strip optional markdown JSON fences while preserving raw content when unfenced."""
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def _parse_ollama_metrics(
    payload: dict[str, Any],
    *,
    elapsed_ms: float,
) -> tuple[int, int, float, int]:
    """Extract `(prompt_tokens, completion_tokens, latency_ms, eval_duration_ns)` from Ollama."""
    prompt_tokens = int(payload.get("prompt_eval_count") or 0)
    completion_tokens = int(payload.get("eval_count") or 0)
    eval_duration_ns = int(payload.get("eval_duration") or 0)
    total_duration_ns = int(payload.get("total_duration") or 0)
    latency_ms = total_duration_ns / 1_000_000.0 if total_duration_ns > 0 else elapsed_ms
    return prompt_tokens, completion_tokens, latency_ms, eval_duration_ns


def _compute_tokens_per_sec(
    *,
    completion_tokens: int,
    eval_duration_ns: int,
    latency_ms: float,
) -> float:
    if completion_tokens <= 0:
        return 0.0
    if eval_duration_ns > 0:
        return round(completion_tokens / (eval_duration_ns / 1_000_000_000.0), 3)
    if latency_ms > 0:
        return round(completion_tokens / (latency_ms / 1_000.0), 3)
    return 0.0


class OllamaModelProvider:
    """Async Ollama `/api/chat` provider with Semaphore(1), native `think`, and JSON retries."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "qwen3.5:4b",
        num_ctx: int = 8192,
        num_predict: int | None = None,
        keep_alive: str = "5m",
        timeout_seconds: float = 120.0,
        enable_thinking: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._num_ctx = num_ctx
        self._num_predict = num_predict
        self._keep_alive = keep_alive
        self._timeout_seconds = timeout_seconds
        self._enable_thinking = enable_thinking
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )
        # M1 16 GiB invariant: serialize every inference/eviction call so KV-cache never duplicates.
        self._semaphore = asyncio.Semaphore(1)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        model_name: str | None = None,
        enable_thinking: bool | None = None,
        num_predict: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> "OllamaModelProvider":
        """Construct an OllamaModelProvider from typed runtime Settings."""
        return cls(
            base_url=settings.ollama_base_url,
            model_name=model_name or settings.ollama_model,
            num_ctx=settings.ollama_num_ctx,
            num_predict=(num_predict if num_predict is not None else settings.ollama_num_predict),
            keep_alive=settings.ollama_keep_alive,
            timeout_seconds=settings.ollama_timeout_seconds,
            enable_thinking=(
                enable_thinking if enable_thinking is not None else settings.ollama_enable_thinking
            ),
            client=client,
        )

    @property
    def model_name(self) -> str:
        """Return default configured Ollama model identifier."""
        return self._model_name

    @property
    def num_ctx(self) -> int:
        """Return configured Ollama context window size."""
        return self._num_ctx

    @property
    def num_predict(self) -> int | None:
        """Return optional default output token cap (None means unbounded)."""
        return self._num_predict

    @property
    def enable_thinking(self) -> bool:
        """Return default thinking mode flag."""
        return self._enable_thinking

    async def _post_chat(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Send a serialized POST /api/chat request under asyncio.Semaphore(1)."""
        url = f"{self._base_url}/api/chat"
        async with self._semaphore:
            t0 = time.perf_counter()
            try:
                response = await self._client.post(url, json=body)
            except httpx.HTTPError as exc:
                raise ServiceUnavailableError(
                    f"Ollama request failed ({type(exc).__name__}): {exc}",
                    details={"url": url, "model": body.get("model")},
                ) from exc
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if response.status_code >= 400:
            raise ServiceUnavailableError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:300]}",
                details={
                    "status_code": response.status_code,
                    "model": body.get("model"),
                },
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ServiceUnavailableError(
                "Ollama returned non-JSON response payload.",
                details={"model": body.get("model")},
            ) from exc

        if not isinstance(data, dict):
            raise ServiceUnavailableError(
                "Ollama returned unexpected response structure.",
                details={"model": body.get("model")},
            )
        return data, elapsed_ms

    def _build_chat_payload(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None,
        temperature: float,
        enable_thinking: bool | None,
        max_tokens: int | None,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str, bool]:
        target_model = model or self._model_name
        thinking_flag = enable_thinking if enable_thinking is not None else self._enable_thinking
        options: dict[str, Any] = {
            "num_ctx": self._num_ctx,
            "temperature": temperature,
        }
        effective_max_tokens = max_tokens if max_tokens is not None else self._num_predict
        if effective_max_tokens is not None:
            options["num_predict"] = effective_max_tokens

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": thinking_flag,
            "keep_alive": self._keep_alive,
            "options": options,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        return payload, target_model, thinking_flag

    async def generate_text(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a plain-text completion from Ollama `/api/chat`."""
        payload, target_model, thinking_flag = self._build_chat_payload(
            messages,
            model=model,
            temperature=temperature,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )
        data, elapsed_ms = await self._post_chat(payload)

        message_obj = data.get("message") or {}
        content = str(message_obj.get("content") or "")
        thinking_raw = message_obj.get("thinking")
        thinking_text = str(thinking_raw) if thinking_raw else None

        prompt_tokens, completion_tokens, latency_ms, eval_ns = _parse_ollama_metrics(
            data, elapsed_ms=elapsed_ms
        )
        usage = LLMUsage(
            model_name=target_model,
            thinking_enabled=thinking_flag,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 3),
            tokens_per_sec=_compute_tokens_per_sec(
                completion_tokens=completion_tokens,
                eval_duration_ns=eval_ns,
                latency_ms=latency_ms,
            ),
            retry_count=0,
            json_valid=True,
        )
        return LLMResponse(
            content=content,
            thinking=thinking_text,
            usage=usage,
            raw_metadata={
                "done_reason": data.get("done_reason"),
                "load_duration_ns": data.get("load_duration"),
                "eval_duration_ns": eval_ns,
            },
        )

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
        """Generate grammar-constrained JSON validated against a Pydantic v2 schema."""
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        json_schema = response_schema.model_json_schema()
        conversation = list(messages)

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency_ms = 0.0
        total_eval_ns = 0
        last_raw_text = ""
        last_thinking: str | None = None
        last_errors: list[dict[str, Any]] | str = ""
        target_model = model or self._model_name
        thinking_flag = enable_thinking if enable_thinking is not None else self._enable_thinking

        for attempt in range(max_retries + 1):
            payload, target_model, thinking_flag = self._build_chat_payload(
                conversation,
                model=model,
                temperature=temperature,
                enable_thinking=enable_thinking,
                max_tokens=max_tokens,
                json_schema=json_schema,
            )
            data, elapsed_ms = await self._post_chat(payload)

            message_obj = data.get("message") or {}
            raw_text = str(message_obj.get("content") or "")
            thinking_raw = message_obj.get("thinking")
            last_thinking = str(thinking_raw) if thinking_raw else None
            last_raw_text = raw_text

            prompt_tok, completion_tok, latency_ms, eval_ns = _parse_ollama_metrics(
                data, elapsed_ms=elapsed_ms
            )
            total_prompt_tokens += prompt_tok
            total_completion_tokens += completion_tok
            total_latency_ms += latency_ms
            total_eval_ns += eval_ns

            candidate = _extract_json_candidate(raw_text)
            try:
                parsed = response_schema.model_validate_json(candidate)
            except ValidationError as exc:
                sanitized_errors: list[dict[str, Any]] = [
                    {
                        "loc": [str(part) for part in err.get("loc", ())],
                        "msg": str(err.get("msg", "")),
                        "type": str(err.get("type", "")),
                    }
                    for err in exc.errors()
                ]
                last_errors = sanitized_errors
                logger.warning(
                    "ollama_structured_validation_retry",
                    model=target_model,
                    attempt=attempt,
                    max_retries=max_retries,
                    error_count=len(sanitized_errors),
                )
                if attempt >= max_retries:
                    break

                conversation.append(LLMMessage(role="assistant", content=raw_text or "{}"))
                error_summary = json.dumps(sanitized_errors, ensure_ascii=False)
                conversation.append(
                    LLMMessage(
                        role="user",
                        content=(
                            "Your previous JSON output failed Pydantic schema validation with "
                            f"these exact errors: {error_summary}. "
                            "Return ONLY a valid JSON object strictly matching the required schema."
                        ),
                    )
                )
                continue

            usage = LLMUsage(
                model_name=target_model,
                thinking_enabled=thinking_flag,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_ms=round(total_latency_ms, 3),
                tokens_per_sec=_compute_tokens_per_sec(
                    completion_tokens=total_completion_tokens,
                    eval_duration_ns=total_eval_ns,
                    latency_ms=total_latency_ms,
                ),
                retry_count=attempt,
                json_valid=True,
            )
            return StructuredResponse[SchemaT](
                parsed=parsed,
                raw_text=raw_text,
                thinking=last_thinking,
                usage=usage,
            )

        failed_usage = LLMUsage(
            model_name=target_model,
            thinking_enabled=thinking_flag,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_prompt_tokens + total_completion_tokens,
            latency_ms=round(total_latency_ms, 3),
            tokens_per_sec=_compute_tokens_per_sec(
                completion_tokens=total_completion_tokens,
                eval_duration_ns=total_eval_ns,
                latency_ms=total_latency_ms,
            ),
            retry_count=max_retries,
            json_valid=False,
        )
        raise StructuredOutputError(
            f"Model '{target_model}' failed to satisfy schema '{response_schema.__name__}' "
            f"after {max_retries} retries.",
            model_name=target_model,
            retry_count=max_retries,
            last_raw_text=last_raw_text,
            validation_errors=last_errors,
            usage=failed_usage,
        )

    async def flush_model(self, *, model: str | None = None) -> None:
        """Evict the active Ollama model from memory via keep_alive=0."""
        target_model = model or self._model_name
        url = f"{self._base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [],
            "keep_alive": 0,
            "stream": False,
        }
        async with self._semaphore:
            try:
                response = await self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                raise ServiceUnavailableError(
                    f"Failed to flush Ollama model '{target_model}': {exc}",
                    details={"model": target_model, "url": url},
                ) from exc

        if response.status_code == 404:
            logger.info("ollama_flush_model_not_loaded", model=target_model)
            return
        if response.status_code >= 400:
            raise ServiceUnavailableError(
                f"Ollama model flush returned HTTP {response.status_code}: {response.text[:200]}",
                details={"model": target_model, "status_code": response.status_code},
            )
        logger.info("ollama_model_flushed", model=target_model)

    async def list_models(self, *, timeout_seconds: float | None = None) -> list[str]:
        """Return names of locally pulled Ollama models from GET /api/tags."""
        url = f"{self._base_url}/api/tags"
        timeout = timeout_seconds if timeout_seconds is not None else 5.0
        try:
            response = await self._client.get(url, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(
                f"Ollama unreachable at {self._base_url}: {exc}",
                details={"url": url},
            ) from exc
        if response.status_code != 200:
            raise ServiceUnavailableError(
                f"Ollama /api/tags returned HTTP {response.status_code}",
                details={"status_code": response.status_code},
            )
        data = response.json()
        raw_models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(raw_models, list):
            return []
        return [
            str(entry["name"])
            for entry in raw_models
            if isinstance(entry, dict) and entry.get("name")
        ]

    async def check_health(self, *, timeout_seconds: float | None = None) -> tuple[bool, str]:
        """Check whether the local Ollama server is reachable via GET /api/tags."""
        try:
            models = await self.list_models(timeout_seconds=timeout_seconds)
        except ServiceUnavailableError as exc:
            return False, exc.message
        return True, f"Ollama reachable ({len(models)} local models available)"

    async def close(self) -> None:
        """Close the underlying httpx.AsyncClient when owned by this provider."""
        if self._owns_client:
            await self._client.aclose()


def build_docling_flush_hook(
    provider: ModelProvider,
    *,
    model: str | None = None,
) -> BeforeParseHook:
    """Create a BeforeParseHook that flushes the active LLM before Docling runs."""

    async def _flush_before_parse() -> None:
        await provider.flush_model(model=model)

    return _flush_before_parse


def create_docling_parser_with_flush(
    provider: ModelProvider,
    *,
    model: str | None = None,
    converter_factory: Callable[[], Any] | None = None,
) -> DoclingParser:
    """Instantiate DoclingParser wired to flush the local LLM via keep_alive=0 first."""
    return DoclingParser(
        before_parse_hook=build_docling_flush_hook(provider, model=model),
        converter_factory=converter_factory,
    )
