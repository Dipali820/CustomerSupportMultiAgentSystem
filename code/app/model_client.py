"""Shared OpenAI-compatible LLM client with bounded provider fallback.

The module never logs prompts, response text, SDK exception messages, or
credentials. Provider and model names are read from environment variables (or
the ``code/.env`` file) and remain configurable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, TypeVar
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from pydantic import BaseModel, ValidationError


ProviderName = Literal["groq", "gemini"]
StructuredModel = TypeVar("StructuredModel", bound=BaseModel)
LOGGER = logging.getLogger(__name__)
_MODEL_CALL_CONTEXT: ContextVar[tuple[str, str, int]] = ContextVar(
    "az4c_model_call_context", default=("unavailable", "unavailable", 1)
)
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
RETRY_DELAY_SECONDS = 0.25
REQUEST_TIMEOUT_SECONDS = 30.0


@contextmanager
def model_call_context(run_id: str, agent_name: str, agent_attempt: int):
    """Attach safe orchestration metadata to actual provider-call log events."""
    safe_run_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(run_id))[:64] or "unavailable"
    safe_agent = re.sub(r"[^A-Za-z0-9_-]", "_", str(agent_name))[:64] or "unavailable"
    safe_attempt = agent_attempt if isinstance(agent_attempt, int) and agent_attempt > 0 else 1
    token: Token[tuple[str, str, int]] = _MODEL_CALL_CONTEXT.set(
        (safe_run_id, safe_agent, safe_attempt)
    )
    try:
        yield
    finally:
        _MODEL_CALL_CONTEXT.reset(token)


def _call_log_fields(settings: ProviderSettings, attempt: int) -> tuple[str, str, int, str, str, int]:
    run_id, agent_name, agent_attempt = _MODEL_CALL_CONTEXT.get()
    return (
        run_id,
        agent_name,
        agent_attempt,
        settings.name,
        settings.model or "unavailable",
        attempt,
    )

_PROVIDER_DEFAULTS: dict[ProviderName, tuple[str, str]] = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "gemini": (
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ),
}


class LLMConfigurationError(RuntimeError):
    """The environment does not define a usable provider configuration."""


class LLMProviderError(RuntimeError):
    """Configured providers failed; the message contains only safe categories."""

    def __init__(self, message: str, *, failures: tuple[tuple[str, str], ...] = ()):
        self.failures = failures
        super().__init__(message)


class LLMRequestError(RuntimeError):
    """A provider rejected the request or its requested output mode."""


class StructuredOutputError(RuntimeError):
    """A model response could not be parsed or validated as requested."""

    def __init__(self, message: str, *, repair_instruction: str | None = None):
        self.repair_instruction = repair_instruction or (
            "The previous response failed validation. Correct the requested structured output "
            "and return only the requested fields as JSON."
        )
        super().__init__(message)


@dataclass(frozen=True)
class ProviderSettings:
    name: ProviderName
    api_key: str | None = field(repr=False)
    base_url: str
    model: str | None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.model)


@dataclass(frozen=True)
class LLMConfig:
    primary_provider: ProviderName
    fallback_provider: ProviderName | None
    providers: Mapping[ProviderName, ProviderSettings]


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ModelResponse:
    content: str
    provider: ProviderName
    model: str
    duration_seconds: float
    usage: Usage | None = None
    parsed: Any | None = None


def load_config(*, env: Mapping[str, str] | None = None) -> LLMConfig:
    """Load provider settings, reading ``code/.env`` independent of CWD.

    Passing ``env`` is useful for isolated tests and skips dotenv loading. Empty
    model variables mean that provider is unavailable; no model name is
    hardcoded here.
    """
    if env is None:
        load_dotenv(dotenv_path=ENV_FILE, override=False)
        values: Mapping[str, str] = os.environ
    else:
        values = env

    primary = _provider_name(values.get("PRIMARY_LLM_PROVIDER", "groq"), "PRIMARY_LLM_PROVIDER")
    fallback_value = values.get("FALLBACK_LLM_PROVIDER", "gemini").strip().casefold()
    fallback = _provider_name(fallback_value, "FALLBACK_LLM_PROVIDER") if fallback_value else None
    if primary == fallback:
        raise LLMConfigurationError("PRIMARY_LLM_PROVIDER and FALLBACK_LLM_PROVIDER must be different")

    providers: dict[ProviderName, ProviderSettings] = {}
    for name, (key_variable, default_base_url) in _PROVIDER_DEFAULTS.items():
        prefix = name.upper()
        api_key = _clean(values.get(key_variable))
        base_url = _clean(values.get(f"{prefix}_BASE_URL")) or default_base_url
        model = _clean(values.get(f"{prefix}_MODEL"))
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"https", "http"} or not parsed_url.netloc:
            raise LLMConfigurationError(f"{prefix}_BASE_URL must be an absolute HTTP(S) URL")
        providers[name] = ProviderSettings(name, api_key, base_url.rstrip("/"), model)

    if not any(providers[name].is_configured for name in (primary, fallback) if name is not None):
        raise LLMConfigurationError(
            "No configured LLM provider is available; set a provider API key and model name"
        )
    return LLMConfig(primary, fallback, providers)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _provider_name(value: str, variable: str) -> ProviderName:
    normalized = value.strip().casefold()
    if normalized not in _PROVIDER_DEFAULTS:
        raise LLMConfigurationError(f"{variable} must be 'groq' or 'gemini'")
    return normalized  # type: ignore[return-value]


def _failure_category(error: APIError) -> str:
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return "authentication"
    if isinstance(error, APIResponseValidationError):
        return "invalid_response"
    if isinstance(error, RateLimitError):
        return "rate_limit"
    if isinstance(error, (APITimeoutError, APIConnectionError, InternalServerError)):
        return "transient"
    if isinstance(error, (BadRequestError, UnprocessableEntityError)):
        return "request_error"
    if isinstance(error, APIStatusError):
        status = error.status_code
        if status == 429:
            return "rate_limit"
        if status in {408, 409, 425} or status >= 500:
            return "transient"
        if status in {401, 403}:
            return "authentication"
        if 400 <= status < 500:
            return "request_error"
    return "provider_error"


class ModelClient:
    """Reusable, lazily initialized Groq/Gemini-compatible chat client."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        client_factory: Callable[[ProviderSettings], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config if config is not None else load_config()
        self._client_factory = client_factory
        self._sleep = sleep
        self._clients: dict[ProviderName, Any] = {}

    def _client(self, settings: ProviderSettings) -> Any:
        if settings.name not in self._clients:
            if not settings.is_configured:
                raise LLMConfigurationError(
                    f"{settings.name.upper()} requires its API key and model name"
                )
            if self._client_factory is not None:
                client = self._client_factory(settings)
            else:
                client = OpenAI(
                    api_key=settings.api_key,
                    base_url=settings.base_url,
                    max_retries=0,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            self._clients[settings.name] = client
        return self._clients[settings.name]

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
        response_model: type[StructuredModel] | None = None,
    ) -> ModelResponse:
        """Create one chat completion, optionally parsing JSON into a model.

        Pydantic validation occurs after a provider succeeds. Invalid generated
        output is not treated as provider unavailability and never activates
        fallback.
        """
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            raise TypeError("system_prompt and user_prompt must be strings")
        if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if response_model is not None and not issubclass(response_model, BaseModel):
            raise TypeError("response_model must be a Pydantic BaseModel class")

        structured = json_mode or response_model is not None
        primary = self.config.providers[self.config.primary_provider]
        fallback = (
            self.config.providers[self.config.fallback_provider]
            if self.config.fallback_provider is not None
            else None
        )
        failures: list[tuple[ProviderName, str]] = []

        if primary.is_configured:
            result, failure = self._try_primary(
                primary,
                system_prompt,
                user_prompt,
                temperature,
                max_tokens,
                structured,
            )
            if result is not None:
                return self._parse_structured(result, response_model, structured)
            assert failure is not None
            failures.append((primary.name, failure))
        else:
            failures.append((primary.name, "configuration_missing"))
            LOGGER.warning(
                "LLM provider skipped provider=%s category=configuration_missing",
                primary.name,
            )

        if fallback is None or not fallback.is_configured:
            if fallback is not None:
                failures.append((fallback.name, "configuration_missing"))
                LOGGER.warning(
                    "LLM provider skipped provider=%s category=configuration_missing",
                    fallback.name,
                )
            if not any(category != "configuration_missing" for _, category in failures):
                raise LLMConfigurationError(
                    "No configured LLM provider is available; set a provider API key and model name"
                )
            raise _provider_error(failures) from None

        run_id, agent_name, agent_attempt = _MODEL_CALL_CONTEXT.get()
        LOGGER.info(
            "LLM fallback activated run_id=%s agent=%s agent_attempt=%d primary=%s fallback=%s",
            run_id,
            agent_name,
            agent_attempt,
            primary.name,
            fallback.name,
        )
        result, failure = self._try_fallback(
            fallback,
            system_prompt,
            user_prompt,
            temperature,
            max_tokens,
            structured,
        )
        if result is not None:
            return self._parse_structured(result, response_model, structured)
        assert failure is not None
        failures.append((fallback.name, failure))
        raise _provider_error(failures) from None

    def _try_primary(
        self,
        settings: ProviderSettings,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        structured: bool,
    ) -> tuple[ModelResponse | None, str | None]:
        for attempt in (1, 2):
            started = time.perf_counter()
            log_fields = _call_log_fields(settings, attempt)
            LOGGER.info(
                "LLM call started run_id=%s agent=%s agent_attempt=%d provider=%s model=%s attempt=%d",
                *log_fields,
            )
            try:
                response = self._send(
                    settings, system_prompt, user_prompt, temperature, max_tokens, structured
                )
            except APIError as exc:
                category = _failure_category(exc)
                duration = time.perf_counter() - started
                LOGGER.warning(
                    "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=%s attempt=%d duration=%.3f",
                    *_call_log_fields(settings, attempt)[:-1],
                    category,
                    attempt,
                    duration,
                )
                if category == "request_error":
                    raise LLMRequestError(
                        f"Provider rejected the request (provider={settings.name}, category=request_error)"
                    ) from None
                if category == "invalid_response":
                    raise StructuredOutputError("Provider returned an invalid response format") from None
                if category in {"transient", "rate_limit"} and attempt == 1:
                    LOGGER.info(
                        "LLM retry scheduled run_id=%s agent=%s agent_attempt=%d provider=%s model=%s attempt=2",
                        *_call_log_fields(settings, 2)[:-1],
                    )
                    self._sleep(RETRY_DELAY_SECONDS)
                    continue
                return None, category
            except Exception as exc:
                LOGGER.error(
                    "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=%s attempt=%d",
                    *_call_log_fields(settings, attempt)[:-1],
                    type(exc).__name__,
                    attempt,
                )
                raise
            duration = time.perf_counter() - started
            try:
                result = self._make_response(settings, response, duration)
            except LLMProviderError:
                LOGGER.warning(
                    "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=invalid_response attempt=%d duration=%.3f",
                    *_call_log_fields(settings, attempt),
                    duration,
                )
                raise
            LOGGER.info(
                "LLM call succeeded run_id=%s agent=%s agent_attempt=%d provider=%s model=%s attempt=%d duration=%.3f",
                *_call_log_fields(settings, attempt),
                result.duration_seconds,
            )
            return result, None
        return None, "transient"

    def _try_fallback(
        self,
        settings: ProviderSettings,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        structured: bool,
    ) -> tuple[ModelResponse | None, str | None]:
        started = time.perf_counter()
        LOGGER.info(
            "LLM call started run_id=%s agent=%s agent_attempt=%d provider=%s model=%s attempt=1",
            *_call_log_fields(settings, 1)[:-1],
        )
        try:
            response = self._send(
                settings, system_prompt, user_prompt, temperature, max_tokens, structured
            )
        except APIError as exc:
            category = _failure_category(exc)
            LOGGER.warning(
                "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=%s attempt=1 duration=%.3f",
                *_call_log_fields(settings, 1)[:-1],
                category,
                time.perf_counter() - started,
            )
            if category == "request_error":
                raise LLMRequestError(
                    f"Provider rejected the request (provider={settings.name}, category=request_error)"
                ) from None
            if category == "invalid_response":
                raise StructuredOutputError("Provider returned an invalid response format") from None
            return None, category
        except Exception as exc:
            LOGGER.error(
                "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=%s attempt=1",
                *_call_log_fields(settings, 1)[:-1],
                type(exc).__name__,
            )
            raise
        duration = time.perf_counter() - started
        try:
            result = self._make_response(settings, response, duration)
        except LLMProviderError:
            LOGGER.warning(
                "LLM call failed run_id=%s agent=%s agent_attempt=%d provider=%s model=%s category=invalid_response attempt=1 duration=%.3f",
                *_call_log_fields(settings, 1)[:-1],
                duration,
            )
            raise
        LOGGER.info(
            "LLM call succeeded run_id=%s agent=%s agent_attempt=%d provider=%s model=%s attempt=1 duration=%.3f",
            *_call_log_fields(settings, 1)[:-1],
            result.duration_seconds,
        )
        return result, None

    def _send(
        self,
        settings: ProviderSettings,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        structured: bool,
    ) -> Any:
        client = self._client(settings)
        arguments: dict[str, Any] = {
            "model": settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if structured:
            arguments["response_format"] = {"type": "json_object"}
        return client.chat.completions.create(**arguments)

    @staticmethod
    def _make_response(settings: ProviderSettings, raw_response: Any, duration: float) -> ModelResponse:
        try:
            content = raw_response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError("Provider returned an unreadable completion") from None
        if not isinstance(content, str):
            raise LLMProviderError("Provider returned no text completion")

        raw_usage = getattr(raw_response, "usage", None)
        usage = None
        if raw_usage is not None:
            usage = Usage(
                input_tokens=getattr(raw_usage, "prompt_tokens", None),
                output_tokens=getattr(raw_usage, "completion_tokens", None),
                total_tokens=getattr(raw_usage, "total_tokens", None),
            )
        assert settings.model is not None
        return ModelResponse(content, settings.name, settings.model, duration, usage)

    @staticmethod
    def _parse_structured(
        response: ModelResponse,
        response_model: type[StructuredModel] | None,
        structured: bool,
    ) -> ModelResponse:
        if not structured:
            return response
        try:
            parsed = json.loads(response.content)
        except (json.JSONDecodeError, TypeError):
            raise StructuredOutputError(
                "Provider response was not valid JSON",
                repair_instruction=(
                    "The previous response was not valid JSON. Return exactly one JSON object "
                    "matching the requested fields, with no markdown fences or surrounding text."
                ),
            ) from None
        if response_model is not None:
            try:
                parsed = response_model.model_validate(parsed)
            except ValidationError as exc:
                # ValidationError can contain the full model output; do not
                # attach or log it because it may contain customer information.
                issues = exc.errors(include_url=False, include_input=False)
                issue_summary = "; ".join(
                    f"{'.'.join(str(part) for part in issue.get('loc', ())) or 'root'}:{issue.get('type', 'invalid')}"
                    for issue in issues[:8]
                )
                detail = f" Validation locations/types: {issue_summary}." if issue_summary else ""
                raise StructuredOutputError(
                    "Provider JSON did not match the requested schema." + detail,
                    repair_instruction=(
                        "The previous JSON failed local validation at these field paths/types: "
                        + (issue_summary or "unspecified schema issue")
                        + ". Correct only the structure and allowed field values. Return exactly one "
                        "JSON object matching the requested schema, without markdown or extra text."
                    ),
                ) from None
        return ModelResponse(
            content=response.content,
            provider=response.provider,
            model=response.model,
            duration_seconds=response.duration_seconds,
            usage=response.usage,
            parsed=parsed,
        )


def _provider_error(failures: list[tuple[ProviderName, str]]) -> LLMProviderError:
    summary = ", ".join(f"{provider}:{category}" for provider, category in failures)
    return LLMProviderError(
        f"LLM providers unavailable ({summary})",
        failures=tuple((provider, category) for provider, category in failures),
    )
