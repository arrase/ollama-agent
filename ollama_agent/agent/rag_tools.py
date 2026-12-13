"""Formatting and adaptive offloading helpers for ``rag_search``."""

from __future__ import annotations

import asyncio
import html
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..core.common import WINDOWS_RESERVED_NAMES, atomic_write_text

_MIN_CHAR_BUDGET = 4_000
_CHARS_PER_TOKEN = 4
_CONTEXT_BUDGET_RATIO = 0.25
_SNIPPET_MAX_CHARS = 200
_SAFE_BATCH_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CHUNK_TAG_RE = re.compile(r"<(/?(?:chunk|retrieved_chunks)\b)", re.IGNORECASE)
_NEWLINE_RE = re.compile(r"[\r\n]+")
_RAG_ARTIFACTS_VIRTUAL_DIR = "/agent/artifacts/rag"


def rag_char_budget(num_ctx: int) -> int:
    """Return the inline character budget (~25% of ``num_ctx``, floored at 4,000 chars)."""
    return max(_MIN_CHAR_BUDGET, int(num_ctx * _CHARS_PER_TOKEN * _CONTEXT_BUDGET_RATIO))


def _xml_attr(name: str, value: str) -> str:
    return f'{name}="{html.escape(value, quote=True)}"'


def _escape_chunk_body(text: str) -> str:
    return _CHUNK_TAG_RE.sub(r"&lt;\1", text)


def _sanitize_query(query: str) -> str:
    return _escape_chunk_body(_NEWLINE_RE.sub(" ", query))


def _format_location_attrs(hit: Mapping[str, Any]) -> list[str]:
    attrs: list[str] = []
    start_line = hit.get("start_line")
    end_line = hit.get("end_line")
    if start_line is not None and end_line is not None:
        attrs.append(_xml_attr("lines", f"{start_line}-{end_line}"))
    if (page := hit.get("page")) is not None:
        page_end = hit.get("page_end")
        if page_end is not None and page_end != page:
            attrs.append(_xml_attr("pages", f"{page}-{page_end}"))
        else:
            attrs.append(_xml_attr("page", str(page)))
    if section := hit.get("section"):
        attrs.append(_xml_attr("section", str(section)))
    return attrs


def _format_chunk_attrs(index: int, hit: Mapping[str, Any]) -> str:
    attrs = [
        _xml_attr("index", str(index)),
        _xml_attr("source", str(hit["source"])),
        *_format_location_attrs(hit),
    ]
    chunk_index = hit.get("chunk_index")
    total_chunks = hit.get("total_chunks")
    if chunk_index is not None and total_chunks is not None:
        attrs.append(_xml_attr("chunk", f"{int(chunk_index) + 1}/{int(total_chunks)}"))
    if hit.get("expanded") is True:
        attrs.append(_xml_attr("expanded", "true"))
    if (score := hit.get("score")) is not None:
        attrs.append(_xml_attr("score", f"{float(score):.4f}"))
    return " ".join(attrs)


def format_rag_results(query: str, results: Sequence[Mapping[str, Any]]) -> str:
    """Render RAG search hits inside XML ``<retrieved_chunks>`` framing."""
    chunks = "\n".join(
        f"<chunk {_format_chunk_attrs(idx, hit)}>\n{_escape_chunk_body(str(hit['content']))}\n</chunk>"
        for idx, hit in enumerate(results, start=1)
    )
    return (
        f'Found {len(results)} passage(s) for "{_sanitize_query(query)}":\n'
        f"<retrieved_chunks>\n{chunks}\n</retrieved_chunks>"
    )


def format_truncated_rag_results(
    query: str,
    results: Sequence[Mapping[str, Any]],
    *,
    budget: int,
) -> str:
    """Render a budget-bounded inline XML response without writing to disk (used in stealth mode)."""
    header = (
        f'Found {len(results)} passage(s) for "{_sanitize_query(query)}". '
        "Results were truncated inline to preserve context budget (stealth mode disables disk offloading). "
        "Refine your query, add filters (filename/extensions/path_prefix), or lower top_k for fuller passages.\n"
        "<retrieved_chunks>\n"
    )
    footer = "\n</retrieved_chunks>"
    remaining = max(0, budget - len(header) - len(footer))
    entries: list[str] = []
    for idx, hit in enumerate(results, start=1):
        sep_len = 1 if entries else 0
        open_tag = f"<chunk {_format_chunk_attrs(idx, hit)}>\n"
        close_tag = "\n</chunk>"
        body = _escape_chunk_body(str(hit["content"]))
        entry = f"{open_tag}{body}{close_tag}"
        if sep_len + len(entry) <= remaining:
            entries.append(entry)
            remaining -= sep_len + len(entry)
            continue
        avail = remaining - sep_len - len(open_tag) - len(close_tag) - 3
        if avail > 0:
            entries.append(f"{open_tag}{body[:avail].rstrip()}...{close_tag}")
        break
    chunks = "\n".join(entries)
    return f"{header}{chunks}{footer}"


def _safe_batch_id(tool_call_id: str | None) -> str:
    if (
        tool_call_id
        and _SAFE_BATCH_ID_RE.fullmatch(tool_call_id)
        and tool_call_id.upper() not in WINDOWS_RESERVED_NAMES
    ):
        return f"{tool_call_id}_{uuid.uuid4().hex[:6]}"
    return uuid.uuid4().hex[:12]


def _make_snippet(content: str, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    flat = " ".join(content.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 3].rstrip() + "..."


def _format_offloaded_index(
    query: str,
    results: Sequence[Mapping[str, Any]],
    virtual_path: str,
) -> str:
    entries = "\n".join(
        f"<chunk {_format_chunk_attrs(idx, hit)}>{_escape_chunk_body(_make_snippet(str(hit['content'])))}</chunk>"
        for idx, hit in enumerate(results, start=1)
    )
    return (
        f'Found {len(results)} passage(s) for "{_sanitize_query(query)}". '
        f"Full results were offloaded to {virtual_path} to preserve context budget. "
        f"Use read_file or grep on {virtual_path} to inspect specific passages.\n"
        f"<retrieved_chunks>\n{entries}\n</retrieved_chunks>"
    )


async def offload_rag_results(
    formatted: str,
    *,
    query: str,
    results: Sequence[Mapping[str, Any]],
    artifacts_dir: Path,
    tool_call_id: str | None,
) -> str:
    """Atomically write oversized RAG results to disk and return a compact XML index."""
    batch_id = _safe_batch_id(tool_call_id)
    host_path = artifacts_dir / f"{batch_id}.md"
    await asyncio.to_thread(atomic_write_text, host_path, formatted)
    virtual_path = f"{_RAG_ARTIFACTS_VIRTUAL_DIR}/{batch_id}.md"
    return _format_offloaded_index(query, results, virtual_path)


__all__ = [
    "format_rag_results",
    "format_truncated_rag_results",
    "offload_rag_results",
    "rag_char_budget",
]
