"""Shared type definitions and utilities for the application."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import StrictUndefined, select_autoescape
from jinja2.sandbox import SandboxedEnvironment

from ..i18n import _

DEFAULT_REASONING_EFFORT: str = "default"


def extract_text(content: object) -> str:
    """Convert agent payload content into plain text.

    Non-text multimodal blocks (e.g. images) contribute no plain text, so
    a conversation that attached one must still be readable.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, (list, tuple)):
        return " ".join(filter(None, (extract_text(item) for item in content))).strip()
    if isinstance(content, dict):
        for key in ("text", "content"):
            if key in content:
                return extract_text(content[key])
        return ""
    raise TypeError(f"Unsupported content shape for extract_text: {type(content).__name__}")


def is_pinned_skill_message(msg: object) -> bool:
    """Return True when *msg* is a synthetic HumanMessage injected by SkillsMiddleware."""
    kwargs = getattr(msg, "additional_kwargs", None)
    return isinstance(kwargs, dict) and "lc_source" in kwargs and kwargs["lc_source"] == "pinned_skill"


WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
    }
)


def validate_identifier(name: str, label: str) -> str:
    """Validate that *name* contains only [A-Za-z0-9_-] and is not a reserved system name."""
    name = name.strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(
            _(
                "Invalid {label}. Use only letters, numbers, '_' and '-' (reserved device names not allowed).",
                label=label,
            )
        )
    return name


QUICK_PREVIEW_LIMIT = 60


def shorten(text: str) -> str:
    """Collapse newlines and truncate *text* to QUICK_PREVIEW_LIMIT characters with an ellipsis."""
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if len(flat) <= QUICK_PREVIEW_LIMIT:
        return flat
    return flat[: QUICK_PREVIEW_LIMIT - 3] + "..."


_PRIMARY_ARG_KEYS: tuple[str, ...] = (
    "command",
    "file_path",
    "path",
    "pattern",
    "query",
    "url",
    "question",
    "description",
    "session_id",
    "q",
    "name",
)


def _scalar_text(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return str(value).strip()


def _summarize_search_args(args: Mapping[str, Any]) -> str:
    pattern = _scalar_text(args.get("pattern"))
    if not pattern:
        return ""
    raw_path = args.get("path")
    path = raw_path.strip() if isinstance(raw_path, str) else ""
    if path and path != ".":
        return shorten(f"{pattern} ({path})")
    return shorten(pattern)


def summarize_tool_args(tool_name: str, args: Mapping[str, Any]) -> str:
    """Return a concise single-line preview of a tool call's primary argument."""
    if not args:
        return ""
    if tool_name in ("glob", "grep") and (search_summary := _summarize_search_args(args)):
        return search_summary
    primary = next((text for key in _PRIMARY_ARG_KEYS if (text := _scalar_text(args.get(key)))), "")
    if primary:
        return shorten(primary)
    fallback = next(
        (f"{key}={text}" for key, val in args.items() if key != "subagent_type" and (text := _scalar_text(val))),
        "",
    )
    return shorten(fallback)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to *path* atomically using a temporary file in path.parent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(text)
            tf.flush()
            os.fsync(tf.fileno())
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


_JINJA_ENV = SandboxedEnvironment(
    autoescape=select_autoescape(["html", "xml"], default_for_string=False),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_prompt_template(template_str: str, context: dict[str, Any]) -> str:
    """Render a Jinja2 template string with the provided context dictionary."""
    return _JINJA_ENV.from_string(template_str).render(context)
