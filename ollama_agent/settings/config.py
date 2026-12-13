"""Application configuration management using YAML-based settings."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BeforeValidator,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
    with_config,
)

from ..core import (
    DEFAULT_REASONING_EFFORT,
    ExtendedShowResponse,
    ModelContextWindowError,
    OllamaChatModel,
    atomic_write_text,
    create_ollama_chat_model,
    parse_context_window_input,
    validate_reasoning_effort,
)
from ..i18n import _
from .paths import (
    INSTRUCTIONS_PATH,
    RAG_DIR,
    SETTINGS_PATH,
)

_FORBID_EXTRA = ConfigDict(extra="forbid")
_VALID_DECISIONS = frozenset({"approve", "edit", "reject", "respond"})
_VALID_RETRIEVAL_MODES: tuple[str, ...] = ("hybrid", "dense", "lexical")
_MOUNTED_ROUTE_PREFIXES = ("/agent/", "/skills/", "/tasks/", "/system_skills/", "/project/")

SAMPLING_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0.0, 100_000.0),
    "min_p": (0.0, 1.0),
    "presence_penalty": (-2.0, 2.0),
    "repeat_penalty": (0.0, 2.0),
}


def _coerce_sampling_value(value: float | int | str, *, is_int: bool) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            return int(value) if is_int else float(value)
        except ValueError:
            return None
    if is_int:
        return value if isinstance(value, int) else None
    return float(value)


def validate_sampling_param(param: str, value: float | int | str) -> tuple[str, float | int]:
    """Normalize and validate a model sampling parameter name and value."""
    norm_name = param.lower().strip()
    if norm_name == "repetition_penalty":
        norm_name = "repeat_penalty"
    if norm_name not in SAMPLING_PARAM_BOUNDS:
        valid_list = ", ".join(sorted(SAMPLING_PARAM_BOUNDS))
        raise ValueError(
            _(
                "Unknown parameter '{param_name}'. Valid parameters: {valid_list}",
                param_name=param,
                valid_list=valid_list,
            )
        )
    is_int = norm_name == "top_k"
    parsed = _coerce_sampling_value(value, is_int=is_int)
    if parsed is None:
        type_name = "integer" if is_int else "float"
        raise ValueError(
            _(
                "Invalid value '{value_str}' for '{norm_name}'. Expected {type_name}.",
                value_str=str(value),
                norm_name=norm_name,
                type_name=type_name,
            )
        )
    low, high = SAMPLING_PARAM_BOUNDS[norm_name]
    _validate_range(parsed, norm_name, low, high)
    return norm_name, parsed


def _require_positive(value: int, field_name: str) -> None:
    if value <= 0:
        raise ValueError(_("Setting '{field}' must be greater than 0, got {value}", field=field_name, value=value))


def _validate_embedding_dims(value: object) -> None:
    if isinstance(value, int) and not isinstance(value, bool):
        _require_positive(value, "rag.embedding_dims")
        return
    if value != "auto":
        raise ValueError(
            _(
                "Setting '{field}' must be a positive integer or 'auto', got {value}",
                field="rag.embedding_dims",
                value=value,
            )
        )


def _validate_range(value: float, name: str, low: float, high: float) -> None:
    if not (low <= value <= high):
        raise ValueError(_("'{norm_name}' must be between {low} and {high}.", norm_name=name, low=low, high=high))


def _validate_context_window(value: int | str) -> int | str:
    try:
        return parse_context_window_input(value)
    except ModelContextWindowError as exc:
        raise ValueError(str(exc)) from exc


def _validate_interrupt_overrides(overrides: Mapping[str, bool | list[str]], label: str) -> None:
    for tool_name, rule in overrides.items():
        if not tool_name.strip():
            raise ValueError(_("Setting '{label}' cannot contain an empty tool name", label=label))
        if isinstance(rule, list):
            if not rule:
                raise ValueError(
                    _("Setting '{label}.{tool}' must be a non-empty list of decisions", label=label, tool=tool_name)
                )
            invalid = [d for d in rule if d not in _VALID_DECISIONS]
            if invalid:
                raise ValueError(
                    _(
                        "Invalid decision(s) {invalid} in '{label}.{tool}'",
                        invalid=invalid,
                        label=label,
                        tool=tool_name,
                    )
                )


# ---------------------------------------------------------------------------
# Settings dataclasses (CUD-inspired)
# ---------------------------------------------------------------------------


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class ModelSettings:
    name: StrictStr = ""
    base_url: StrictStr = "http://localhost:11434"
    temperature: StrictFloat | StrictInt | None = None
    top_p: StrictFloat | StrictInt | None = None
    top_k: StrictInt | None = None
    min_p: StrictFloat | StrictInt | None = None
    presence_penalty: StrictFloat | StrictInt | None = None
    repeat_penalty: StrictFloat | StrictInt | None = None
    context_window: StrictInt | StrictStr = 10000
    reasoning_effort: Annotated[StrictStr, BeforeValidator(validate_reasoning_effort)] = DEFAULT_REASONING_EFFORT

    def __post_init__(self) -> None:
        self.context_window = _validate_context_window(self.context_window)
        self.reasoning_effort = validate_reasoning_effort(self.reasoning_effort)
        for param_name, (low, high) in SAMPLING_PARAM_BOUNDS.items():
            val = getattr(self, param_name)
            if val is not None:
                _validate_range(val, param_name, low, high)


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class RuntimeSettings:
    allow_traversal: StrictBool = False
    builtin_tool_timeout: StrictInt = 30
    collapse_thinking: StrictBool = True
    inherit_env: StrictBool = True
    language: StrictStr = ""

    def __post_init__(self) -> None:
        if self.builtin_tool_timeout <= 0:
            raise ValueError(
                _("Tool timeout must be greater than 0, got {timeout_s}", timeout_s=self.builtin_tool_timeout)
            )


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class RAGSettings:
    rag_dir: StrictStr = str(RAG_DIR)
    embedder_model: StrictStr = "embeddinggemma-2:740m"
    embedder_base_url: StrictStr = "http://localhost:11434"
    embedding_dims: StrictInt | Literal["auto"] = "auto"
    default_top_k: StrictInt = 5
    chunk_size: StrictInt = 1000
    chunk_overlap: StrictInt = 200
    score_threshold: StrictFloat | StrictInt | None = None
    retrieval_mode: Literal["hybrid", "dense", "lexical"] = "hybrid"
    max_chunks_per_source: StrictInt = 3
    mmr_diversity: StrictFloat | StrictInt | None = None
    neighbor_window: StrictInt = 0
    query_prefix: StrictStr = ""
    document_prefix: StrictStr = ""

    def __post_init__(self) -> None:
        if not self.rag_dir.strip():
            raise ValueError(_("Setting 'rag.rag_dir' must be a non-empty string"))
        _validate_embedding_dims(self.embedding_dims)
        _require_positive(self.default_top_k, "rag.default_top_k")
        if self.chunk_size <= 0 or self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                _(
                    "Invalid chunk configuration: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}",
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
            )
        if self.score_threshold is not None:
            _validate_range(self.score_threshold, "rag.score_threshold", 0.0, 1.0)
        if self.retrieval_mode not in _VALID_RETRIEVAL_MODES:
            raise ValueError(
                _(
                    "Setting '{field}' must be one of {valid}, got '{value}'",
                    field="rag.retrieval_mode",
                    valid=", ".join(_VALID_RETRIEVAL_MODES),
                    value=self.retrieval_mode,
                )
            )
        _require_positive(self.max_chunks_per_source, "rag.max_chunks_per_source")
        if self.mmr_diversity is not None:
            _validate_range(self.mmr_diversity, "rag.mmr_diversity", 0.0, 1.0)
        if self.neighbor_window < 0:
            raise ValueError(
                _(
                    "Setting '{field}' must be greater than or equal to 0, got {value}",
                    field="rag.neighbor_window",
                    value=self.neighbor_window,
                )
            )


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class SubAgentMCPServer:
    """An MCP server attached to a subagent."""

    name: StrictStr = ""
    command: StrictStr = ""
    args: list[StrictStr] = field(default_factory=list)
    env: dict[StrictStr, StrictStr] = field(default_factory=dict)

    def to_connection_config(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "args": self.args,
            "env": self.env,
        }


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class HITLSettings:
    """Human-in-the-loop approval policy configuration."""

    tools: dict[StrictStr, StrictBool | list[StrictStr]] = field(default_factory=dict)
    safe_commands: list[StrictStr] = field(default_factory=list)
    interrupt_read_paths: list[StrictStr] = field(default_factory=list)
    interrupt_write_paths: list[StrictStr] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_interrupt_overrides(self.tools, "hitl.tools")
        for field_name, patterns in (
            ("hitl.interrupt_read_paths", self.interrupt_read_paths),
            ("hitl.interrupt_write_paths", self.interrupt_write_paths),
        ):
            for pattern in patterns:
                if not pattern.startswith(_MOUNTED_ROUTE_PREFIXES):
                    raise ValueError(
                        _(
                            "Setting '{field}' pattern '{pattern}' must target a mounted route ({routes})",
                            field=field_name,
                            pattern=pattern,
                            routes=", ".join(_MOUNTED_ROUTE_PREFIXES),
                        )
                    )
                parts = PurePosixPath(pattern.replace("\\", "/")).parts
                if ".." in parts or "~" in parts:
                    raise ValueError(
                        _(
                            "Setting '{field}' pattern '{pattern}' cannot contain '..' or '~'",
                            field=field_name,
                            pattern=pattern,
                        )
                    )


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class SubAgentSettings:
    """A custom subagent with its own model, skills, and MCP servers."""

    name: StrictStr = ""
    description: StrictStr = ""
    system_prompt: StrictStr = ""
    model: StrictStr = ""
    context_window: StrictInt | StrictStr = 0
    mcp_servers: list[SubAgentMCPServer] = field(default_factory=list)
    interrupt_on: dict[StrictStr, StrictBool | list[StrictStr]] = field(default_factory=dict)
    use_rag: StrictBool = False

    def __post_init__(self) -> None:
        label = f"subagents[{self.name}].interrupt_on" if self.name else "subagents[].interrupt_on"
        _validate_interrupt_overrides(self.interrupt_on, label)
        if self.context_window != 0:
            self.context_window = _validate_context_window(self.context_window)


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class LangSmithSettings:
    api_key: StrictStr = ""
    tracing: StrictBool = False
    project: StrictStr = ""
    endpoint: StrictStr = ""


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class MentionSettings:
    """Configuration for @-mention file/directory context injection."""

    max_file_size: StrictInt = 1_048_576  # 1 MB
    max_files: StrictInt = 100
    max_total_size: StrictInt = 10_485_760  # 10 MB
    max_completions: StrictInt = 200

    def __post_init__(self) -> None:
        _require_positive(self.max_file_size, "mentions.max_file_size")
        _require_positive(self.max_files, "mentions.max_files")
        _require_positive(self.max_total_size, "mentions.max_total_size")
        _require_positive(self.max_completions, "mentions.max_completions")


@with_config(_FORBID_EXTRA)
@dataclass(slots=True)
class Settings:
    model: ModelSettings = field(default_factory=ModelSettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    mentions: MentionSettings = field(default_factory=MentionSettings)
    hitl: HITLSettings = field(default_factory=HITLSettings)
    subagents: list[SubAgentSettings] = field(default_factory=list)
    langsmith: LangSmithSettings = field(default_factory=LangSmithSettings)

    def __post_init__(self) -> None:
        seen_names: set[str] = set()
        for sa in self.subagents:
            name = sa.name.strip()
            if not name:
                raise ValueError(_("Subagent configuration error: name cannot be empty"))
            if name in seen_names:
                raise ValueError(_("Duplicate subagent name: '{name}'", name=name))
            seen_names.add(name)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Settings:
        try:
            return _SETTINGS_ADAPTER.validate_python(raw)
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def setup_environment(self) -> None:
        """Inject settings into the environment variables."""
        if self.langsmith.api_key:
            os.environ["LANGSMITH_API_KEY"] = self.langsmith.api_key
        if self.langsmith.tracing:
            os.environ["LANGSMITH_TRACING"] = "true"
        if self.langsmith.project:
            os.environ["LANGSMITH_PROJECT"] = self.langsmith.project
        if self.langsmith.endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith.endpoint


_SETTINGS_ADAPTER: TypeAdapter[Settings] = TypeAdapter(Settings)


async def build_model_from_settings(
    ms: ModelSettings,
    *,
    name: str | None = None,
    context_window: int | str | None = None,
    show_info: ExtendedShowResponse | None = None,
) -> OllamaChatModel:
    """Build an OllamaChatModel from ModelSettings with optional overrides."""
    return await create_ollama_chat_model(
        model=name or ms.name,
        base_url=ms.base_url,
        context_window=context_window if context_window is not None else ms.context_window,
        reasoning_effort=ms.reasoning_effort,
        temperature=ms.temperature,
        top_p=ms.top_p,
        top_k=ms.top_k,
        min_p=ms.min_p,
        presence_penalty=ms.presence_penalty,
        repeat_penalty=ms.repeat_penalty,
        show_info=show_info,
    )


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------


def load_settings(settings_path: Path = SETTINGS_PATH) -> Settings:
    """Load settings from YAML file or create defaults."""
    if not settings_path.exists():
        settings = Settings()
        save_settings(settings, settings_path)
        return settings

    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(_("Settings file must contain a YAML mapping: {path}", path=settings_path))
    return Settings.from_dict(raw)


def save_settings(settings: Settings, settings_path: Path = SETTINGS_PATH) -> None:
    """Save settings to YAML file atomically."""
    text = yaml.safe_dump(settings.to_dict(), sort_keys=False, allow_unicode=True)
    atomic_write_text(settings_path, text)


# ---------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------


def _default_instructions_text() -> str:
    return resources.files(__package__).joinpath("prompts/default_instructions.md").read_text(encoding="utf-8").strip()


def load_instructions(instructions_path: Path = INSTRUCTIONS_PATH) -> str:
    """Load agent instructions from file or create it from bundled defaults."""
    if not instructions_path.exists():
        default_text = _default_instructions_text()
        atomic_write_text(instructions_path, default_text + "\n")
        return default_text
    return instructions_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Memory scaffold
# ---------------------------------------------------------------------------


def ensure_memory_file(memory_path: Path) -> None:
    """Ensure the MEMORY.md file exists, creating it with defaults if needed."""
    if not memory_path.exists():
        atomic_write_text(memory_path, "# Long-Term Memory\n\nNo persistent memories yet.\n")


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

VALID_RESET_OPTIONS = {"all", "config-file", "system-prompt"}


def reset_config(
    option: str,
    *,
    settings_path: Path = SETTINGS_PATH,
    instructions_path: Path = INSTRUCTIONS_PATH,
) -> list[str]:
    """Reset configuration or system prompt to defaults."""
    if option not in VALID_RESET_OPTIONS:
        raise ValueError(
            _(
                "Invalid reset option '{option}'. Expected one of: {valid}",
                option=option,
                valid=sorted(VALID_RESET_OPTIONS),
            )
        )

    messages: list[str] = []

    if option in ("all", "config-file"):
        save_settings(Settings(), settings_path)
        messages.append(_("Reset: Restored default configuration at {path}", path=settings_path))

    if option in ("all", "system-prompt"):
        atomic_write_text(instructions_path, _default_instructions_text() + "\n")
        messages.append(_("Reset: Restored default system prompt at {path}", path=instructions_path))

    return messages
