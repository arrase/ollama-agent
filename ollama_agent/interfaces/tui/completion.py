"""Autocompletion helpers and slash command definitions for the TUI."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from itertools import islice
from pathlib import Path

import ollama
from rich.text import Text

from ...agent.episodic_memory import HistoryError
from ...core import shorten
from ...core.models import OllamaChatModel, format_thinking_value, get_model_thinking_config
from ...i18n import _
from ...rag import RAGError
from ...skills import SkillError
from ...tasks import TaskError
from ..commands.models import format_model_size
from ..commands.registry import (
    CMD_AGENTS,
    CMD_CLEAR,
    CMD_CONTEXT,
    CMD_EFFORT,
    CMD_EXIT,
    CMD_MCP,
    CMD_MODEL,
    CMD_NEW,
    CMD_PARAMS,
    CMD_QUEUE,
    CMD_QUIT,
    CMD_RAG,
    CMD_SESSION,
    CMD_SKILL,
    CMD_STEALTH,
    CMD_TASK,
    CMD_YOLO,
    NO_ARG_COMMANDS,
    get_root_commands,
    get_subcommands,
)
from ..commands.sessions import get_available_sessions
from .protocols import REPLProtocol
from .theme import ACCENT_SKY, FG_PRIMARY, FG_SECONDARY

__all__ = [
    "AT_MENTION_RE",
    "CMD_AGENTS",
    "CMD_CLEAR",
    "CMD_CONTEXT",
    "CMD_EFFORT",
    "CMD_EXIT",
    "CMD_MCP",
    "CMD_MODEL",
    "CMD_NEW",
    "CMD_PARAMS",
    "CMD_QUEUE",
    "CMD_QUIT",
    "CMD_RAG",
    "CMD_SESSION",
    "CMD_SKILL",
    "CMD_STEALTH",
    "CMD_TASK",
    "CMD_YOLO",
    "NO_ARG_COMMANDS",
    "file_completions",
    "is_exact_completion_match",
    "slash_completions",
]

_log = logging.getLogger(__name__)

# @-mention regex: matches @"quoted", @'quoted', or @bare at word boundaries.
AT_MENTION_RE = re.compile(r"""(?:^|[\s\(\[\{<])@(?:"([^"]*)|'([^']*)|([^\s"'\(\[\{<>,;]*))$""")
_EXCLUDED_COMPLETION_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)
_MODEL_CACHE_TTL = 10.0
_SUBCOMMAND_PARTS_COUNT = 2
_ARGUMENT_PARTS_COUNT = 3
_model_cache: dict[str, tuple[float, list[ollama.ListResponse.Model]]] = {}
_model_refresh_inflight: set[str] = set()


def is_exact_completion_match(text: str, option_id: str) -> bool:
    """Return True when *text* already ends with an exact completion match for *option_id*."""
    if text.strip() == option_id:
        return True
    match = AT_MENTION_RE.search(text)
    return bool(match and match.group(3) == option_id and not option_id.endswith("/"))


def _format_completion(label: str, meta: str = "", *, width: int = 12, color: str = FG_PRIMARY) -> Text:
    """Format a single completion row safely without Rich markup parsing."""
    padded = f"{label:<{width}}" if width else label
    if not meta:
        return Text(padded, style=f"bold {color}")
    return Text.assemble((padded, f"bold {color}"), " ", (meta, f"dim {FG_SECONDARY}"))


def _list_models_sync(base_url: str) -> list[ollama.ListResponse.Model]:
    """Fetch the list of available Ollama models synchronously."""
    client = ollama.Client(host=base_url, timeout=2.0)
    response = client.list()
    return list(response.models)


def _refresh_models_in_background(base_url: str, *, on_complete: Callable[[], None] | None = None) -> None:
    if base_url in _model_refresh_inflight:
        return
    _model_refresh_inflight.add(base_url)
    fetch = _list_models_sync

    def _worker() -> None:
        try:
            models = fetch(base_url)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Background model list refresh failed for %s: %s", base_url, exc)
            return
        finally:
            _model_refresh_inflight.discard(base_url)
        _model_cache[base_url] = (time.monotonic(), models)
        if on_complete is not None:
            on_complete()

    threading.Thread(target=_worker, daemon=True).start()


def _get_cached_models(
    base_url: str,
    *,
    on_complete: Callable[[], None] | None = None,
) -> list[ollama.ListResponse.Model]:
    now = time.monotonic()
    if base_url in _model_cache:
        ts, models = _model_cache[base_url]
        if now - ts >= _MODEL_CACHE_TTL:
            _refresh_models_in_background(base_url, on_complete=on_complete)
        return models
    _refresh_models_in_background(base_url, on_complete=on_complete)
    return []


def _complete_root_commands(token: str) -> list[tuple[str, Text]]:
    token_lower = token.lower()
    return [
        (cmd, _format_completion(cmd, desc, color=ACCENT_SKY))
        for cmd, desc in get_root_commands()
        if cmd.startswith(token_lower)
    ]


def _complete_effort(prefix: str, token: str, runtime_model: OllamaChatModel | None) -> list[tuple[str, Text]]:
    token_lower = token.lower()
    thinking_cfg = get_model_thinking_config(runtime_model.show_info) if runtime_model else None
    results: list[tuple[str, Text]] = []
    if "default".startswith(token_lower):
        results.append((f"{prefix} default", _format_completion("default", _("(model default)"), color=ACCENT_SKY)))
    if not (thinking_cfg and "values" in thinking_cfg):
        return results

    default = thinking_cfg.get("default")
    for val in thinking_cfg["values"]:
        v_str = format_thinking_value(val)
        if v_str.lower().startswith(token_lower):
            def_label = _("(default)") if val == default else ""
            results.append((f"{prefix} {v_str}", _format_completion(v_str, def_label, color=ACCENT_SKY)))
    return results


def _complete_subcommands(root_cmd: str, sub_token: str) -> list[tuple[str, Text]]:
    subcommands = get_subcommands()
    if root_cmd not in subcommands:
        return []
    token_lower = sub_token.lower()
    return [
        (f"{root_cmd} {sub}", _format_completion(sub, desc, color=ACCENT_SKY))
        for sub, desc in subcommands[root_cmd]
        if sub.startswith(token_lower)
    ]


def _complete_model_args(
    root_cmd: str,
    sub_cmd: str,
    arg_token: str,
    base_url: str,
    *,
    on_models_loaded: Callable[[], None] | None = None,
) -> list[tuple[str, Text]]:
    models = _get_cached_models(base_url, on_complete=on_models_loaded)
    return [
        (
            f"{root_cmd} {sub_cmd} {m.model}",
            _format_completion(m.model, format_model_size(m.size), width=30),
        )
        for m in models
        if m.model and m.model.startswith(arg_token)
    ]


def _complete_context_args(root_cmd: str, sub_cmd: str, arg_token: str) -> list[tuple[str, Text]]:
    presets = ("4096", "8192", "16384", "32768", "65536", "131072", "max")
    tok_label = _("tokens")
    return [
        (f"{root_cmd} {sub_cmd} {p}", _format_completion(p, tok_label, width=10))
        for p in presets
        if p.startswith(arg_token)
    ]


def _complete_task_args(root_cmd: str, sub_cmd: str, arg_token: str, repl: REPLProtocol) -> list[tuple[str, Text]]:
    try:
        tasks = repl.task_ctx.task_manager.list_all()
    except (OSError, ValueError, TaskError):
        return []
    return [
        (f"{root_cmd} {sub_cmd} {tid}", _format_completion(tid, t.title, width=20))
        for tid, t in tasks
        if tid.startswith(arg_token)
    ]


def _complete_skill_args(root_cmd: str, sub_cmd: str, arg_token: str, repl: REPLProtocol) -> list[tuple[str, Text]]:
    try:
        skills = repl.skills_ctx.skill_manager.list_all()
    except (OSError, ValueError, SkillError):
        return []
    return [
        (f"{root_cmd} {sub_cmd} {sid}", _format_completion(sid, shorten(s.description), width=20))
        for sid, s in skills
        if sid.startswith(arg_token)
    ]


def _complete_session_args(root_cmd: str, sub_cmd: str, arg_token: str) -> list[tuple[str, Text]]:
    try:
        sessions = get_available_sessions()
    except (OSError, HistoryError):
        return []
    steps_label = _("steps")
    return [
        (
            f"{root_cmd} {sub_cmd} {s['thread_id']}",
            _format_completion(s["thread_id"][:8], f"{s['steps']} {steps_label}", width=10),
        )
        for s in sessions
        if s["thread_id"].startswith(arg_token)
    ]


def _complete_rag_args(root_cmd: str, sub_cmd: str, arg_token: str, repl: REPLProtocol) -> list[tuple[str, Text]]:
    try:
        names = repl.list_rag_database_names()
    except (RAGError, OSError):
        return []
    return [
        (f"{root_cmd} {sub_cmd} {name}", _format_completion(name, width=20))
        for name in names
        if name.startswith(arg_token)
    ]


def _complete_queue_args(
    root_cmd: str, sub_cmd: str, arg_token: str, prompt_queue: Sequence[str]
) -> list[tuple[str, Text]]:
    clean_arg = arg_token.lstrip("#")
    return [
        (f"{root_cmd} {sub_cmd} {idx}", _format_completion(f"#{idx}", shorten(item), width=0))
        for idx, item in enumerate(prompt_queue, 1)
        if not clean_arg or str(idx).startswith(clean_arg)
    ]


def _complete_arguments(
    root_cmd: str,
    sub_cmd: str,
    arg_token: str,
    repl: REPLProtocol,
    prompt_queue: Sequence[str],
    *,
    on_models_loaded: Callable[[], None] | None = None,
) -> list[tuple[str, Text]]:
    if root_cmd == CMD_MODEL and sub_cmd == "set":
        return _complete_model_args(
            root_cmd,
            sub_cmd,
            arg_token,
            repl.runtime.settings.model.base_url,
            on_models_loaded=on_models_loaded,
        )
    if root_cmd == CMD_EFFORT and sub_cmd == "set":
        return _complete_effort(f"{CMD_EFFORT} set", arg_token, repl.runtime.model)
    if root_cmd == CMD_QUEUE and sub_cmd in ("rm", "remove", "delete"):
        return _complete_queue_args(root_cmd, sub_cmd, arg_token, prompt_queue)

    static_handlers: dict[str, tuple[tuple[str, ...], Callable[[str, str, str], list[tuple[str, Text]]]]] = {
        CMD_CONTEXT: (("set",), _complete_context_args),
        CMD_SESSION: (("resume", "switch", "delete"), _complete_session_args),
    }
    if (static := static_handlers.get(root_cmd)) is not None and sub_cmd in static[0]:
        return static[1](root_cmd, sub_cmd, arg_token)

    repl_handlers = {
        CMD_TASK: (("run", "delete"), _complete_task_args),
        CMD_SKILL: (("show", "delete"), _complete_skill_args),
        CMD_RAG: (("load", "delete"), _complete_rag_args),
    }
    if (entry := repl_handlers.get(root_cmd)) is not None and sub_cmd in entry[0]:
        return entry[1](root_cmd, sub_cmd, arg_token, repl)
    return []


def slash_completions(
    text: str,
    repl: REPLProtocol,
    prompt_queue: Sequence[str],
    *,
    on_models_loaded: Callable[[], None] | None = None,
) -> list[tuple[str, Text]]:
    """Build slash-command autocomplete candidates for the current input *text*."""
    has_trailing_space = text[-1:].isspace()
    tokens = text.split()
    if not tokens:
        return []
    if has_trailing_space:
        tokens.append("")
    num_parts = len(tokens)

    # Level 0: Root commands (e.g., "/" or "/mo")
    if num_parts == 1:
        return _complete_root_commands(tokens[0])

    root_cmd = tokens[0].lower()

    # Level 1: Subcommands (e.g., "/task " or "/task r")
    if num_parts == _SUBCOMMAND_PARTS_COUNT:
        if root_cmd == CMD_EFFORT:
            return _complete_subcommands(CMD_EFFORT, tokens[1]) + _complete_effort(
                CMD_EFFORT, tokens[1], repl.runtime.model
            )
        if root_cmd == CMD_MODEL:
            base_url = repl.runtime.settings.model.base_url
            if base_url not in _model_cache or time.monotonic() - _model_cache[base_url][0] >= _MODEL_CACHE_TTL:
                _refresh_models_in_background(base_url, on_complete=on_models_loaded)
        return _complete_subcommands(root_cmd, tokens[1])

    # Level 2: Arguments / Dynamic entities (e.g., "/task run ")
    if num_parts == _ARGUMENT_PARTS_COUNT:
        return _complete_arguments(
            root_cmd,
            tokens[1].lower(),
            tokens[2],
            repl,
            prompt_queue,
            on_models_loaded=on_models_loaded,
        )

    return []


def _format_file_meta(path: Path) -> str:
    try:
        return f"{path.stat().st_size / 1024:.1f} KB"
    except OSError:
        return _("file")


def _should_skip_dir(dirname: str, *, show_hidden: bool) -> bool:
    return dirname in _EXCLUDED_COMPLETION_DIRS or (not show_hidden and dirname.startswith("."))


def _matches_prefix(name: str, rel_lower: str, prefix_lower: str) -> bool:
    return name.lower().startswith(prefix_lower) or rel_lower.startswith(prefix_lower)


def _match_subdirs(
    root_path: Path,
    dirs: list[str],
    cwd: Path,
    prefix_lower: str,
    *,
    show_hidden: bool,
) -> tuple[list[str], list[tuple[str, str]]]:
    next_dirs: list[str] = []
    matched: list[tuple[str, str]] = []
    dir_label = _("dir")
    for dirname in sorted(dirs):
        if _should_skip_dir(dirname, show_hidden=show_hidden):
            continue
        rel = (root_path / dirname).relative_to(cwd).as_posix() + "/"
        rel_lower = rel.lower()
        matches_dir = _matches_prefix(dirname, rel_lower, prefix_lower)
        if not matches_dir and not prefix_lower.startswith(rel_lower):
            continue
        next_dirs.append(dirname)
        if matches_dir and rel_lower != prefix_lower:
            matched.append((rel, dir_label))
    return next_dirs, matched


def _iter_matching_files(
    root_path: Path,
    files: list[str],
    cwd: Path,
    prefix_lower: str,
    *,
    show_hidden: bool,
) -> Iterator[tuple[str, str]]:
    for filename in sorted(files):
        if not show_hidden and filename.startswith("."):
            continue
        file_path = root_path / filename
        rel = file_path.relative_to(cwd).as_posix()
        if _matches_prefix(filename, rel.lower(), prefix_lower):
            yield rel, _format_file_meta(file_path)


def _iter_file_matches(
    search_dir: Path,
    cwd: Path,
    prefix_lower: str,
    *,
    show_hidden: bool,
) -> Iterator[tuple[str, str]]:
    for root, dirs, files in os.walk(search_dir):
        root_path = Path(root)
        next_dirs, matched_dirs = _match_subdirs(root_path, dirs, cwd, prefix_lower, show_hidden=show_hidden)
        dirs[:] = next_dirs
        yield from matched_dirs
        yield from _iter_matching_files(root_path, files, cwd, prefix_lower, show_hidden=show_hidden)


def file_completions(token: str, max_completions: int = 15) -> Iterator[tuple[str, Text]]:
    """Yield `@`-mention file and directory completions matching *token*."""
    cwd = Path.cwd().resolve()
    normalized = token.replace("\\", "/")
    dir_part, sep, prefix = normalized.rpartition("/")
    search_dir = (cwd / dir_part).resolve() if sep else cwd

    try:
        rel_dir = search_dir.relative_to(cwd)
    except ValueError:
        return

    if not search_dir.is_dir():
        return

    show_hidden = prefix.startswith(".")
    prefix_lower = ("" if rel_dir == Path() else f"{rel_dir.as_posix().lower()}/") + prefix.lower()
    matches = _iter_file_matches(search_dir, cwd, prefix_lower, show_hidden=show_hidden)

    for rel, meta in islice(matches, max_completions):
        yield rel, _format_completion(rel, meta, width=30, color=ACCENT_SKY)
