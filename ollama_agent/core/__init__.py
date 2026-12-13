"""Core module with types, models and shared utilities."""

from .common import (
    DEFAULT_REASONING_EFFORT,
    WINDOWS_RESERVED_NAMES,
    atomic_write_text,
    extract_text,
    is_pinned_skill_message,
    render_prompt_template,
    shorten,
    summarize_tool_args,
    validate_identifier,
)
from .models import (
    REASONING_HIDE_VALUES,
    ExtendedShowResponse,
    ModelCapabilityError,
    ModelContextWindowError,
    OllamaChatModel,
    check_ollama_version,
    create_ollama_async_client,
    create_ollama_chat_model,
    ensure_model_supports_tools,
    extract_embedding_length,
    fetch_model_show_info,
    get_model_thinking_config,
    model_supports_tools,
    parse_context_window_input,
    validate_and_normalize_effort,
    validate_reasoning_effort,
)
from .parsers import (
    ThinkTagParser,
)
from .prompt_processor import (
    PromptProcessingError,
    process_prompt_mentions,
)
from .resource_manager import (
    require_text,
    resolve_from_matches,
    resolve_unique_match,
)

__all__ = [
    "DEFAULT_REASONING_EFFORT",
    "REASONING_HIDE_VALUES",
    "WINDOWS_RESERVED_NAMES",
    "ExtendedShowResponse",
    "ModelCapabilityError",
    "ModelContextWindowError",
    "OllamaChatModel",
    "PromptProcessingError",
    "ThinkTagParser",
    "atomic_write_text",
    "check_ollama_version",
    "create_ollama_async_client",
    "create_ollama_chat_model",
    "ensure_model_supports_tools",
    "extract_embedding_length",
    "extract_text",
    "fetch_model_show_info",
    "get_model_thinking_config",
    "is_pinned_skill_message",
    "model_supports_tools",
    "parse_context_window_input",
    "process_prompt_mentions",
    "render_prompt_template",
    "require_text",
    "resolve_from_matches",
    "resolve_unique_match",
    "shorten",
    "summarize_tool_args",
    "validate_and_normalize_effort",
    "validate_identifier",
    "validate_reasoning_effort",
]
