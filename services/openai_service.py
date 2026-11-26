"""Server-side gateway to the OpenAI Responses API, used only for structured outputs.

Rules kept by this module:
* the API key never leaves the server and is never logged;
* request and response bodies are never logged, and SDK exceptions (whose messages can echo the
  input) are reduced to a short reason code before they leave this module;
* responses are requested with ``store=False``;
* every failure becomes :class:`AIUnavailable`, so callers can always fall back to local output.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Model families that reason before answering: they take ``reasoning`` instead of ``temperature``.
REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")
DEFAULT_TEMPERATURE = 0.2

USER_MESSAGES = {
    "disabled": "AI assistance is turned off. The local analysis is not affected.",
    "not_configured": "AI assistance is not configured on this server. The local analysis is not affected.",
    "auth": "AI assistance is unavailable because the server's API key was rejected. The local analysis is not affected.",
    "timeout": "AI assistance took too long to respond. The local analysis is not affected.",
    "rate_limited": "AI assistance is busy at the moment. Please try again in a minute.",
    "budget": "This session has reached its limit of AI requests. The local analysis remains available.",
    "invalid_response": "AI assistance returned an incomplete answer. The local analysis is not affected.",
    "refused": "AI assistance could not answer that request. The local analysis is not affected.",
    "busy": "Another AI request for this page is still running. Please wait a moment.",
    "unavailable": "AI assistance is temporarily unavailable. The local analysis is not affected.",
}


class AIUnavailable(RuntimeError):
    """The optional AI layer could not produce a usable answer. Local features are unaffected."""

    def __init__(self, reason: str = "unavailable", message: str | None = None) -> None:
        self.reason = reason if reason in USER_MESSAGES else "unavailable"
        super().__init__(message or USER_MESSAGES[self.reason])


@dataclass(frozen=True)
class CallRecord:
    """Metadata about one API call. Never contains input or output text."""

    purpose: str
    model: str
    ok: bool
    reason: str | None
    latency_ms: float
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0


def classify_error(exc: BaseException) -> str:
    """Map an SDK or parsing exception to a reason code without inspecting its message."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return "invalid_response"
    try:
        import openai
    except ImportError:  # pragma: no cover - the SDK is a declared dependency
        return "unavailable"
    if isinstance(exc, openai.APITimeoutError):  # subclass of APIConnectionError: check first
        return "timeout"
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "auth"
    if isinstance(exc, openai.RateLimitError):
        return "rate_limited"
    if isinstance(exc, (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError,
                        openai.APIResponseValidationError)):
        return "invalid_response"
    return "unavailable"


def _usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    details = getattr(usage, "input_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) if details is not None else 0
    return int(getattr(usage, "input_tokens", 0) or 0), int(cached or 0), int(getattr(usage, "output_tokens", 0) or 0)


class OpenAIGateway:
    """Thin, bounded wrapper around ``client.responses.parse``."""

    def __init__(self, config: Mapping[str, Any], client_factory: Callable[..., Any] | None = None) -> None:
        self.enabled = bool(config.get("OPENAI_ENABLED"))
        self._api_key = str(config.get("OPENAI_API_KEY") or "")
        self.model = str(config.get("OPENAI_MODEL") or "gpt-5.4-mini")
        self.reasoning_effort = str(config.get("OPENAI_REASONING_EFFORT") or "").strip()
        self.timeout = float(config.get("OPENAI_TIMEOUT_SECONDS", 20.0))
        self.max_retries = int(config.get("OPENAI_MAX_RETRIES", 1))
        self.max_output_tokens = int(config.get("OPENAI_MAX_OUTPUT_TOKENS", 900))
        self._client_factory = client_factory
        self._client: Any = None
        self._lock = threading.Lock()
        self.listeners: list[Callable[[CallRecord], None]] = []

    @property
    def configured(self) -> bool:
        return self.enabled and bool(self._api_key)

    @property
    def is_reasoning_model(self) -> bool:
        return self.model.lower().startswith(REASONING_MODEL_PREFIXES)

    def _client_instance(self) -> Any:
        with self._lock:
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory()
                else:
                    from openai import OpenAI

                    self._client = OpenAI(api_key=self._api_key, timeout=self.timeout, max_retries=self.max_retries)
            return self._client

    def _emit(self, record: CallRecord) -> None:
        for listener in list(self.listeners):
            try:
                listener(record)
            except Exception:  # a metrics listener must never break a request
                logger.debug("AI call listener failed", exc_info=False)

    def structured(
        self,
        schema: type[SchemaT],
        *,
        instructions: str,
        payload: Mapping[str, Any],
        purpose: str,
        max_output_tokens: int | None = None,
    ) -> SchemaT:
        """Send ``payload`` (as JSON data) and return a validated ``schema`` instance."""
        if not self.enabled:
            raise AIUnavailable("disabled")
        if not self._api_key:
            raise AIUnavailable("not_configured")

        limit = min(max_output_tokens or self.max_output_tokens, self.max_output_tokens * 2)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": json.dumps(payload, ensure_ascii=False),
            "text_format": schema,
            "max_output_tokens": limit,
            "store": False,
            # Requests of one kind share a long static prefix; this improves prompt-cache hits.
            "prompt_cache_key": f"medrec-{purpose}",
        }
        if self.is_reasoning_model:
            # Valid effort values differ between model generations, so the model's own default is
            # used unless OPENAI_REASONING_EFFORT is set. The output limit also covers hidden
            # reasoning tokens, so leave headroom for them.
            if self.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            kwargs["max_output_tokens"] = limit + 1500
        else:
            kwargs["temperature"] = DEFAULT_TEMPERATURE

        started = time.perf_counter()
        response = None
        try:
            response = self._client_instance().responses.parse(**kwargs)
            parsed = getattr(response, "output_parsed", None)
            status = getattr(response, "status", "completed")
            if status != "completed":
                raise AIUnavailable("invalid_response")
            if parsed is None:
                raise AIUnavailable("refused")
            result = parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
        except AIUnavailable as exc:
            self._finish(purpose, started, response, ok=False, reason=exc.reason)
            raise
        except Exception as exc:  # noqa: BLE001 - every provider failure becomes a fallback
            reason = classify_error(exc)
            self._finish(purpose, started, response, ok=False, reason=reason)
            raise AIUnavailable(reason) from None
        self._finish(purpose, started, response, ok=True, reason=None)
        return result

    def _finish(self, purpose: str, started: float, response: Any, *, ok: bool, reason: str | None) -> None:
        latency_ms = (time.perf_counter() - started) * 1000
        input_tokens, cached, output_tokens = _usage(response)
        if ok:
            logger.info("AI request completed (purpose=%s, %.0f ms, tokens in=%d out=%d)",
                        purpose, latency_ms, input_tokens, output_tokens)
        else:
            logger.warning("AI request failed (purpose=%s, reason=%s, %.0f ms)", purpose, reason, latency_ms)
        self._emit(CallRecord(purpose, self.model, ok, reason, latency_ms, input_tokens, cached, output_tokens))


def suppress_provider_logs() -> None:
    """The SDK and its HTTP stack can log request bodies at DEBUG level; keep them quiet."""
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
