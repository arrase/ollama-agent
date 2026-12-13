"""Model capabilities, runtime creation, and validation logic."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
import ollama
from langchain_ollama import ChatOllama
from packaging.version import InvalidVersion
from packaging.version import parse as parse_version
from pydantic import Field

from ..i18n import _

_log = logging.getLogger(__name__)

MIN_OLLAMA_VERSION = "0.34.3"

REASONING_OFF_VALUES = ("false", "0", "disabled", "off")
REASONING_HIDE_VALUES = (*REASONING_OFF_VALUES, "hide")
REASONING_ON_VALUES = ("true", "1", "enabled", "on")

_REASONING_EFFORT_NAME = "Reasoning effort"
_EMPTY_FIELD_MSG = "{name} cannot be empty."

# Reasoning effort is forwarded verbatim to Ollama's "think" parameter and written to
# settings.yaml, so it is restricted to a short opaque token.
_REASONING_EFFORT_RE = re.compile(r"[A-Za-z0-9_.:+-]{1,32}")


class ExtendedShowResponse(ollama.ShowResponse):
    """Extended ShowResponse capturing the thinking metadata advertised by Ollama."""

    thinking: Any = None


class ModelCapabilityError(RuntimeError):
    """Raised when the selected model cannot run tool calls."""


class ModelContextWindowError(RuntimeError):
    """Raised when the context window for a model cannot be resolved."""


def get_ollama_version(base_url: str) -> str:
    """Fetch the Ollama server version string from the /api/version endpoint."""
    url = f"{base_url.rstrip('/')}/api/version"
    try:
        response = httpx.get(url, timeout=5.0)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
        raise ModelCapabilityError(
            _("Could not connect to Ollama at '{base_url}': {exc}", base_url=base_url, exc=exc)
        ) from exc
    # A 200 with a non-JSON or unexpected body must not escape as KeyError/JSONDecodeError.
    version = data.get("version") if isinstance(data, dict) else None
    if not isinstance(version, str) or not version:
        raise ModelCapabilityError(
            _(
                "Could not connect to Ollama at '{base_url}': {exc}",
                base_url=base_url,
                exc="missing 'version' field in /api/version response",
            )
        )
    return version


def check_ollama_version(base_url: str) -> str:
    """Check that the Ollama server version meets the minimum requirement.

    Returns the detected Ollama version string if valid.
    Raises ModelCapabilityError if the version is lower than MIN_OLLAMA_VERSION
    or cannot be parsed.
    """
    version_str = get_ollama_version(base_url)
    try:
        parsed_version = parse_version(version_str)
    except InvalidVersion as exc:
        raise ModelCapabilityError(
            _(
                "Invalid Ollama version '{version}' reported by '{base_url}'.",
                version=version_str,
                base_url=base_url,
            )
        ) from exc
    if parsed_version < parse_version(MIN_OLLAMA_VERSION):
        raise ModelCapabilityError(
            _(
                "Ollama version {version} is lower than required {min_version}. "
                "Please update your Ollama installation.",
                version=version_str,
                min_version=MIN_OLLAMA_VERSION,
            )
        )
    return version_str


OLLAMA_HTTP_TIMEOUT = httpx.Timeout(30.0, connect=5.0)
OLLAMA_CHAT_TIMEOUT = httpx.Timeout(None, connect=5.0)


def create_ollama_async_client(base_url: str) -> ollama.AsyncClient:
    """Build an AsyncClient with a bounded timeout.

    ``ollama.AsyncClient`` defaults to ``timeout=None``, i.e. an httpx client that will
    wait forever. Callers must also close it (``async with``) to release the pool.
    """
    return ollama.AsyncClient(host=base_url.rstrip("/"), timeout=OLLAMA_HTTP_TIMEOUT)


async def _show_model(model: str, base_url: str) -> ExtendedShowResponse:
    """Fetch Ollama model metadata asynchronously."""
    try:
        async with create_ollama_async_client(base_url) as client:
            res: ExtendedShowResponse = await client._request(  # noqa: SLF001
                ExtendedShowResponse,
                "POST",
                "/api/show",
                json={"model": model},
            )
            return res
    except Exception as exc:
        raise ModelCapabilityError(_("Failed to fetch metadata for '{model}': {exc}", model=model, exc=exc)) from exc


async def fetch_model_show_info(model: str, base_url: str) -> ExtendedShowResponse:
    """Fetch Ollama /api/show metadata for a model."""
    return await _show_model(model, base_url)


def _parse_modelfile_param(text: str, param_name: str, *, require_prefix: bool = False) -> str | None:
    prefix = r"PARAMETER\s+" if require_prefix else r"(?:PARAMETER\s+)?"
    pattern = rf"^\s*{prefix}{re.escape(param_name)}\s+([^\s\n]+)"
    matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
    return matches[-1].strip("\"'") if matches else None


def _parse_num_ctx(text: str, *, require_prefix: bool = False) -> int | None:
    val = _parse_modelfile_param(text, "num_ctx", require_prefix=require_prefix)
    return int(val) if val and val.isascii() and val.isdigit() and int(val) > 0 else None


def _parse_positive_model_info_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    s = str(value)
    return int(s) if s.isascii() and s.isdigit() and int(s) > 0 else None


def _max_positive_model_info_int(model_info: dict[str, Any], suffix: str) -> int | None:
    values = [
        parsed
        for k, v in model_info.items()
        if str(k).endswith(suffix) and (parsed := _parse_positive_model_info_int(v)) is not None
    ]
    return max(values, default=None)


def _model_context_length(model_info: dict[str, Any]) -> int | None:
    return _max_positive_model_info_int(model_info, "context_length")


def extract_embedding_length(model_info: dict[str, Any]) -> int | None:
    """Extract embedding vector length from Ollama model_info metadata."""
    arch = model_info.get("general.architecture")
    if isinstance(arch, str) and arch:
        arch_len = _parse_positive_model_info_int(model_info.get(f"{arch}.embedding_length"))
        if arch_len is not None:
            return arch_len
    return _max_positive_model_info_int(model_info, "embedding_length")


def _extract_capabilities(model: str, show_info: ExtendedShowResponse) -> set[str]:
    caps = show_info.capabilities
    if isinstance(caps, list):
        return {str(c).lower() for c in caps}
    raise ModelCapabilityError(
        _("Unexpected capabilities format for model '{model}': {type}", model=model, type=type(caps).__name__)
    )


async def get_model_capabilities(
    model: str,
    base_url: str,
    *,
    show_info: ExtendedShowResponse | None = None,
) -> set[str]:
    """Extract capabilities for a model."""
    response = show_info if show_info is not None else await _show_model(model, base_url)
    return _extract_capabilities(model, response)


async def model_supports_tools(
    model: str,
    base_url: str,
    *,
    show_info: ExtendedShowResponse | None = None,
) -> bool:
    """Check if a model supports tool calls."""
    return "tools" in await get_model_capabilities(model, base_url, show_info=show_info)


async def ensure_model_supports_tools(
    model: str,
    base_url: str,
    *,
    show_info: ExtendedShowResponse | None = None,
) -> None:
    """Raise ModelCapabilityError if the model doesn't support tools."""
    if not await model_supports_tools(model, base_url, show_info=show_info):
        raise ModelCapabilityError(_("Model '{model}' does not support tools.", model=model))


def get_model_thinking_config(response: ExtendedShowResponse | None) -> dict[str, Any] | None:
    """Extract thinking configuration from Ollama show metadata."""
    if response is None:
        return None
    return response.thinking if isinstance(response.thinking, dict) else None


def parse_context_window_input(value: int | str) -> int | str:
    """Validate and normalize a context_window value to a positive int or 'max'."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned == "max":
            return "max"
        if cleaned.isascii() and cleaned.isdigit() and int(cleaned) > 0:
            return int(cleaned)
        raise ModelContextWindowError(
            _("Invalid context_window '{value}'. Expected a positive integer or 'max'.", value=value)
        )
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelContextWindowError(_("context_window must be greater than zero."))
    return value


def resolve_context_window(
    model: str,
    context_window: int | str,
    *,
    show_info: ExtendedShowResponse,
) -> int:
    """Resolve the effective context window for a model."""
    parsed = parse_context_window_input(context_window)
    if isinstance(parsed, int):
        return parsed

    if isinstance(show_info.modelinfo, dict) and (resolved := _model_context_length(show_info.modelinfo)):
        return resolved

    for text, require_prefix in ((show_info.parameters, False), (show_info.modelfile, True)):
        if text and (resolved := _parse_num_ctx(text, require_prefix=require_prefix)):
            return resolved

    raise ModelContextWindowError(
        _(
            "Failed to determine the context window for '{model}'. "
            "Define context_window in the settings or config file.",
            model=model,
        )
    )


def format_thinking_value(val: object) -> str:
    """Format an Ollama thinking control value as a normalized string."""
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _has_thinking_values(thinking_cfg: dict[str, Any]) -> bool:
    raw_values = thinking_cfg.get("values")
    return isinstance(raw_values, (list, tuple)) and bool(raw_values)


def _first_enabled_thinking_value(values: list[Any], *, default: bool | str | None) -> bool | str | None:
    if default is not False and default is not None:
        return default
    for val in values:
        if val is not False and val is not None:
            return val if isinstance(val, bool) else str(val)
    return None


def _match_thinking_effort(
    effort: str,
    thinking_cfg: dict[str, Any],
    model_name: str,
) -> tuple[bool, bool | str | None, str | None]:
    """Match an effort token against Ollama thinking metadata.

    Returns ``(matched, resolved_value, warning_msg)``.
    """
    raw_values = thinking_cfg.get("values")
    values: list[Any] = list(raw_values) if isinstance(raw_values, (list, tuple)) else []
    default: bool | str | None = thinking_cfg.get("default")
    effort_lower = effort.lower()

    is_off = effort_lower in REASONING_OFF_VALUES
    is_on = effort_lower in REASONING_ON_VALUES

    for v in values:
        if (v is False and is_off) or (v is True and is_on):
            return True, v, None
        if not isinstance(v, bool) and str(v).lower() == effort_lower:
            return True, str(v), None

    if is_on:
        enabled = _first_enabled_thinking_value(values, default=default)
        if enabled is not None:
            return True, enabled, None

    if is_off:
        return (
            False,
            default,
            _(
                "Model '{model}' is a thinking-only model. reasoning_effort='disabled' is not supported; "
                "thinking will remain enabled.",
                model=model_name,
            ),
        )

    return (
        False,
        default,
        _(
            "Invalid reasoning effort '{effort}'. Allowed values are: {allowed}",
            effort=effort,
            allowed=", ".join(format_thinking_value(v) for v in values),
        ),
    )


def resolve_ollama_reasoning(
    model: str,
    effort: str,
    *,
    show_info: ExtendedShowResponse,
) -> bool | str | None:
    """Translate reasoning_effort to Ollama's native reasoning setting using /api/show metadata."""
    thinking_cfg = get_model_thinking_config(show_info)
    effort_lower = effort.lower()
    is_default = effort_lower in ("default", "hide")

    if thinking_cfg is not None and is_default:
        default_val: bool | str | None = thinking_cfg.get("default")
        return default_val
    if thinking_cfg is not None and _has_thinking_values(thinking_cfg):
        matched, resolved, msg = _match_thinking_effort(effort, thinking_cfg, model)
        if not matched and msg is not None:
            _log.warning(msg)
        return resolved

    if "thinking" not in _extract_capabilities(model, show_info):
        return None

    if is_default or effort_lower in REASONING_ON_VALUES:
        return True
    if effort_lower in REASONING_OFF_VALUES:
        return False
    return effort


def _find_param_in_modelfile(
    param: str,
    meta_sources: tuple[tuple[str | None, bool], ...],
    *,
    is_int: bool,
) -> int | float | None:
    for text, require_prefix in meta_sources:
        if not text:
            continue
        raw = _parse_modelfile_param(text, param, require_prefix=require_prefix)
        if raw is None and param == "repeat_penalty":
            raw = _parse_modelfile_param(text, "repetition_penalty", require_prefix=require_prefix)
        if raw is not None:
            try:
                return int(raw) if is_int else float(raw)
            except ValueError:
                _log.warning(_("Ignoring invalid value '{raw}' for parameter '{param}'.", raw=raw, param=param))
    return None


def resolve_model_parameters(
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repeat_penalty: float | None = None,
    show_info: ExtendedShowResponse,
) -> dict[str, tuple[Any, str]]:
    """Resolve model sampling parameters with precedence: User > Modelfile."""
    user_inputs: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "repeat_penalty": repeat_penalty,
    }

    meta_sources = ((show_info.parameters, False), (show_info.modelfile, True))

    resolved: dict[str, tuple[Any, str]] = {}

    for param, user_val in user_inputs.items():
        is_int = param == "top_k"
        if user_val is not None:
            resolved[param] = (int(user_val) if is_int else float(user_val), "user")
            continue

        found_val = _find_param_in_modelfile(param, meta_sources, is_int=is_int)
        if found_val is not None:
            resolved[param] = (found_val, "modelfile")

    return resolved


class OllamaChatModel(ChatOllama):
    """ChatOllama model with support for extended Ollama options and parameter tracking."""

    num_ctx: int = 0
    min_p: float | None = None
    presence_penalty: float | None = None
    effective_params: dict[str, tuple[Any, str]] = Field(default_factory=dict)
    show_info: Any = Field(default=None, exclude=True)

    def _chat_params(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        params = super()._chat_params(messages, stop=stop, **kwargs)
        options = params.setdefault("options", {})
        if self.min_p is not None:
            options["min_p"] = self.min_p
        if self.presence_penalty is not None:
            options["presence_penalty"] = self.presence_penalty
        return params

    async def aclose(self) -> None:
        """Close the underlying async and sync Ollama HTTP clients."""
        try:
            await self._async_client.close()  # type: ignore[no-untyped-call]
        finally:
            self._client.close()  # type: ignore[no-untyped-call]


async def create_ollama_chat_model(
    *,
    model: str,
    base_url: str,
    context_window: int | str,
    reasoning_effort: str,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repeat_penalty: float | None = None,
    show_info: ExtendedShowResponse | None = None,
) -> OllamaChatModel:
    """Create a native ChatOllama model with resolved runtime settings."""
    host = base_url.rstrip("/")
    validated_effort = validate_reasoning_effort(reasoning_effort)
    resolved_show_info = show_info if show_info is not None else await _show_model(model, host)
    reasoning = resolve_ollama_reasoning(model, validated_effort, show_info=resolved_show_info)
    num_ctx = resolve_context_window(model, context_window, show_info=resolved_show_info)
    resolved_params = resolve_model_parameters(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repeat_penalty=repeat_penalty,
        show_info=resolved_show_info,
    )

    kwargs: dict[str, Any] = {
        "base_url": host,
        "model": model,
        "num_ctx": num_ctx,
        "profile": {"max_input_tokens": num_ctx},
        "client_kwargs": {"timeout": OLLAMA_CHAT_TIMEOUT},
        "effective_params": resolved_params,
        "show_info": resolved_show_info,
    }
    for param, (val, _source) in resolved_params.items():
        kwargs[param] = val
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    return OllamaChatModel(**kwargs)


def validate_reasoning_effort(effort: object) -> str:
    """Normalize and validate reasoning effort value.

    The value is forwarded verbatim to Ollama's ``think`` parameter and persisted to
    settings.yaml, so it is restricted to a short opaque token rather than accepted
    as arbitrary free text.
    """
    if isinstance(effort, bool):
        return "true" if effort else "false"
    if not isinstance(effort, str):
        raise ValueError(_(_EMPTY_FIELD_MSG, name=_REASONING_EFFORT_NAME))
    normalized = effort.strip()
    if not normalized:
        raise ValueError(_(_EMPTY_FIELD_MSG, name=_REASONING_EFFORT_NAME))
    if not _REASONING_EFFORT_RE.fullmatch(normalized):
        raise ValueError(
            _(
                "Invalid reasoning effort '{effort}'. Expected a short token such as "
                "'low', 'high' or 'default' (letters, digits, '_', '.', ':', '+' or '-').",
                effort=normalized,
            )
        )
    return normalized


def validate_and_normalize_effort(
    effort: str,
    thinking_cfg: dict[str, Any] | None,
    model_name: str,
) -> tuple[str | None, str | None]:
    """Validate and normalize effort against model thinking config.

    Returns ``(normalized_effort, message)`` where ``normalized_effort`` is None when
    rejected and ``message`` is the localized warning/error string.
    """
    try:
        norm_effort = validate_reasoning_effort(effort)
    except ValueError as exc:
        return None, str(exc)
    effort_lower = norm_effort.lower()
    if effort_lower in ("default", "hide"):
        return effort_lower, None
    if thinking_cfg is None or not _has_thinking_values(thinking_cfg):
        return norm_effort, None

    matched, resolved, msg = _match_thinking_effort(norm_effort, thinking_cfg, model_name)
    if not matched:
        return None, msg
    if resolved is None:
        return "default", None
    return format_thinking_value(resolved), None
