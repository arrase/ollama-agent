"""Pure Human-in-the-Loop (HITL) policy helpers for DeepAgents middleware."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from deepagents import FilesystemPermission
from deepagents.backends.protocol import BackendProtocol
from deepagents.backends.utils import validate_path
from deepagents.middleware._fs_interrupt import _build_interrupt_on_from_permissions, _candidate_paths
from deepagents.middleware.filesystem import _FS_WCMATCH_FLAGS, _check_fs_permission
from langchain.agents.middleware import InterruptOnConfig
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from wcmatch import glob as wcglob

from ..settings import HITLSettings

SENSITIVE_BUILTIN_TOOLS: tuple[str, ...] = ("execute", "write_file", "edit_file", "delete")
DEFAULT_ALLOWED_DECISIONS: tuple[str, ...] = ("approve", "edit", "reject")

_WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "delete"})
_SHELL_RAW_UNSAFE_CHARS: tuple[str, ...] = ("`", "$", "\n", "\r", "\x00")
_WIN_UNSAFE_CHARS: tuple[str, ...] = ("%", "^", "!")
_SHELL_OPERATOR_CHARS: frozenset[str] = frozenset(";&|<>()")
_UNSAFE_FLAGS: frozenset[str] = frozenset(
    {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls", "--output"}
)
_FS_DOTGLOB_FLAGS = _FS_WCMATCH_FLAGS | wcglob.DOTGLOB
_EXACT_FS_TOOLS: tuple[tuple[str, str, str], ...] = (
    ("read_file", "read", "file_path"),
    ("write_file", "write", "file_path"),
    ("edit_file", "write", "file_path"),
)


def _tokenize_command(text: str) -> list[str]:
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if sys.platform == "win32":
        lexer.quotes = '"'
        lexer.escape = ""
        lexer.escapedquotes = ""
    try:
        return list(lexer)
    except ValueError:
        return []


def _is_unsafe_token(tok: str) -> bool:
    if tok in _UNSAFE_FLAGS or tok.startswith("--output="):
        return True
    return bool(tok) and all(ch in _SHELL_OPERATOR_CHARS for ch in tok)


def is_safe_command(command: str, safe_prefixes: Sequence[str]) -> bool:
    """Return True if *command* is a single shell command matching a safe token prefix."""
    if not command or not safe_prefixes or any(ch in command for ch in _SHELL_RAW_UNSAFE_CHARS):
        return False
    if sys.platform == "win32" and any(ch in command for ch in _WIN_UNSAFE_CHARS):
        return False
    cmd_tokens = _tokenize_command(command)
    if not cmd_tokens or any(_is_unsafe_token(tok) for tok in cmd_tokens):
        return False
    for prefix in safe_prefixes:
        prefix_tokens = _tokenize_command(prefix)
        if prefix_tokens and cmd_tokens[: len(prefix_tokens)] == prefix_tokens:
            return True
    return False


def expand_read_only_patterns(paths: Sequence[str]) -> list[str]:
    """Expand ``/**`` patterns so wcmatch deny rules also cover dotfiles and dot-directories."""
    expanded: list[str] = []
    for pattern in paths:
        expanded.append(pattern)
        if pattern.endswith("/**"):
            prefix = pattern.removesuffix("/**")
            expanded.extend((f"{prefix}/**/.**", f"{prefix}/**/.*/**"))
    return expanded


def is_denied_write_call(
    tool_name: str,
    args: Mapping[str, Any],
    deny_permissions: Sequence[FilesystemPermission],
    backend: BackendProtocol | None = None,
) -> bool:
    """Return True if a write/edit/delete call will be denied by ``FilesystemMiddleware``."""
    if tool_name not in _WRITE_TOOLS or not deny_permissions:
        return False
    raw_path = args.get("file_path")
    if not isinstance(raw_path, str):
        return False
    try:
        normalized = validate_path(raw_path)
    except ValueError:
        return False
    rules = list(deny_permissions)
    return any(_check_fs_permission(rules, "write", path) == "deny" for path in _candidate_paths(backend, normalized))


def _make_dotglob_exact_when(
    patterns: Sequence[str],
    path_arg_name: str,
    backend: BackendProtocol,
) -> Callable[[Any], bool]:
    pattern_tuple = tuple(patterns)

    def when(req: Any) -> bool:  # noqa: ANN401
        raw_path = req.tool_call.get("args", {}).get(path_arg_name)
        if not isinstance(raw_path, str):
            return False
        try:
            normalized = validate_path(raw_path)
        except ValueError:
            return False
        return any(
            wcglob.globmatch(candidate, pattern, flags=_FS_DOTGLOB_FLAGS)
            for candidate in _candidate_paths(backend, normalized)
            for pattern in pattern_tuple
        )

    return when


def build_fs_interrupt_configs(
    hitl_settings: HITLSettings,
    active_routes: Sequence[str],
    backend: BackendProtocol,
) -> dict[str, InterruptOnConfig]:
    """Build per-tool ``InterruptOnConfig`` predicates for configured filesystem interrupt paths."""
    prefixes = tuple(active_routes)
    rules: list[FilesystemPermission] = []
    patterns_by_op: dict[str, list[str]] = {}
    if read_paths := [p for p in hitl_settings.interrupt_read_paths if p.startswith(prefixes)]:
        rules.append(FilesystemPermission(operations=["read"], paths=read_paths, mode="interrupt"))
        patterns_by_op["read"] = read_paths
    if write_paths := [p for p in hitl_settings.interrupt_write_paths if p.startswith(prefixes)]:
        rules.append(FilesystemPermission(operations=["write"], paths=write_paths, mode="interrupt"))
        patterns_by_op["write"] = write_paths
    configs = _build_interrupt_on_from_permissions(rules, backend)
    for tool_name, op, path_arg in _EXACT_FS_TOOLS:
        if tool_name in configs and op in patterns_by_op:
            configs[tool_name] = InterruptOnConfig(
                allowed_decisions=configs[tool_name]["allowed_decisions"],
                when=_make_dotglob_exact_when(patterns_by_op[op], path_arg, backend),
            )
    return configs


def is_ask_user_enabled(
    interactive: bool,  # noqa: FBT001
    overrides: Mapping[str, bool | Sequence[str]],
) -> bool:
    """Return True when the ``ask_user`` tool should be exposed and enabled."""
    return interactive and overrides.get("ask_user") is not False


def describe_tool_call(_tool_call: object, _state: object, _runtime: object) -> str:
    """Return a subagent badge description when executing inside a subagent."""
    try:
        meta = get_config().get("metadata", {})
    except RuntimeError:
        return ""
    if "lc_subagent_tool_call_id" in meta and "lc_agent_name" in meta:
        name = str(meta["lc_agent_name"]).replace("]", "")
        return f"[agent:{name}]" if name else ""
    return ""


def _wrap_fs_when(
    fs_when: Callable[[Any], bool],
    should_interrupt_tool: Callable[[Any], bool],
    paused_tool_call_ids: set[str] | None,
) -> Callable[[Any], bool]:
    def when(req: Any) -> bool:  # noqa: ANN401
        tool_call_id = req.tool_call.get("id")
        if tool_call_id and paused_tool_call_ids is not None and tool_call_id in paused_tool_call_ids:
            return True
        if not fs_when(req):
            return False
        return should_interrupt_tool(req)

    return when


def _build_override_entry(
    tool_name: str,
    *,
    rule: Literal[True] | Sequence[str],
    should_interrupt_tool: Callable[[Any], bool],
    should_interrupt_ask_user: Callable[[Any], bool] | None,
) -> dict[str, Any]:
    if rule is True:
        decisions = ["respond"] if tool_name == "ask_user" else list(DEFAULT_ALLOWED_DECISIONS)
    else:
        decisions = list(dict.fromkeys(rule))
    entry: dict[str, Any] = {
        "allowed_decisions": decisions,
        "description": describe_tool_call,
    }
    when_fn = should_interrupt_ask_user if tool_name == "ask_user" else should_interrupt_tool
    if when_fn is not None:
        entry["when"] = when_fn
    return entry


def _apply_tool_overrides(
    config: dict[str, Any],
    tool_overrides: Mapping[str, bool | Sequence[str]],
    should_interrupt_tool: Callable[[Any], bool],
    should_interrupt_ask_user: Callable[[Any], bool] | None,
    *,
    include_ask_user: bool,
) -> None:
    for tool_name, rule in tool_overrides.items():
        if rule is False:
            config.pop(tool_name, None)
            continue
        if tool_name == "ask_user" and not include_ask_user:
            continue
        config[tool_name] = _build_override_entry(
            tool_name,
            rule=rule,
            should_interrupt_tool=should_interrupt_tool,
            should_interrupt_ask_user=should_interrupt_ask_user,
        )


def _apply_fs_interrupt_configs(
    config: dict[str, Any],
    fs_interrupt_configs: Mapping[str, Any],
    should_interrupt_tool: Callable[[Any], bool],
    paused_tool_call_ids: set[str] | None,
) -> None:
    for tool_name, fs_cfg in fs_interrupt_configs.items():
        if tool_name in config:
            continue
        config[tool_name] = {
            "allowed_decisions": list(DEFAULT_ALLOWED_DECISIONS),
            "when": _wrap_fs_when(fs_cfg["when"], should_interrupt_tool, paused_tool_call_ids),
            "description": describe_tool_call,
        }


def build_interrupt_config(
    mcp_tools: Sequence[BaseTool],
    should_interrupt_tool: Callable[[Any], bool],
    *,
    should_interrupt_ask_user: Callable[[Any], bool] | None = None,
    tool_overrides: Mapping[str, bool | Sequence[str]] | None = None,
    include_ask_user: bool = False,
    fs_interrupt_configs: Mapping[str, Any] | None = None,
    paused_tool_call_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the ``interrupt_on`` mapping for sensitive built-in, MCP, filesystem, and interactive tools."""
    config: dict[str, Any] = {
        tool_name: {
            "allowed_decisions": list(DEFAULT_ALLOWED_DECISIONS),
            "when": should_interrupt_tool,
            "description": describe_tool_call,
        }
        for tool_name in (*SENSITIVE_BUILTIN_TOOLS, *(t.name for t in mcp_tools))
    }

    if include_ask_user:
        ask_cfg: dict[str, Any] = {
            "allowed_decisions": ["respond"],
            "description": describe_tool_call,
        }
        if should_interrupt_ask_user is not None:
            ask_cfg["when"] = should_interrupt_ask_user
        config["ask_user"] = ask_cfg

    if tool_overrides:
        _apply_tool_overrides(
            config,
            tool_overrides,
            should_interrupt_tool,
            should_interrupt_ask_user,
            include_ask_user=include_ask_user,
        )

    if fs_interrupt_configs:
        _apply_fs_interrupt_configs(config, fs_interrupt_configs, should_interrupt_tool, paused_tool_call_ids)

    return config
