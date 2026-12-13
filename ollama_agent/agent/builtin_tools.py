"""Built-in tools and shared runtime state."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool, ToolException

from ..i18n import _
from ..rag import RAGError, get_rag_manager, set_rag_manager
from ..settings import HISTORY_DB_PATH, MEMORY_PATH
from .episodic_memory import (
    HistoryError,
    format_past_conversations_context,
    get_past_conversation_transcript,
    search_past_conversations_in_db,
)
from .rag_tools import format_rag_results, format_truncated_rag_results, offload_rag_results, rag_char_budget

MAX_RAG_SEARCH_TOP_K = 50
_DEFAULT_EFFECTIVE_CONTEXT_WINDOW = 10_000
_TOOL_TIMEOUT: ContextVar[int] = ContextVar("ollama_agent_tool_timeout", default=30)
_ACTIVE_THREAD_ID: ContextVar[str] = ContextVar("ollama_agent_active_thread_id", default="")
_EFFECTIVE_CONTEXT_WINDOW: ContextVar[int] = ContextVar(
    "ollama_agent_effective_context_window",
    default=_DEFAULT_EFFECTIVE_CONTEXT_WINDOW,
)
_STEALTH_MODE: ContextVar[bool] = ContextVar("ollama_agent_stealth_mode", default=False)


def reset_tool_state() -> None:
    """Reset the active runtime tool state back to defaults."""
    _TOOL_TIMEOUT.set(30)
    _ACTIVE_THREAD_ID.set("")
    _EFFECTIVE_CONTEXT_WINDOW.set(_DEFAULT_EFFECTIVE_CONTEXT_WINDOW)
    _STEALTH_MODE.set(False)
    set_rag_manager(None)


def set_tool_timeout(timeout: int) -> None:
    if timeout <= 0:
        raise ValueError(_("Tool timeout must be greater than 0, got {timeout_s}", timeout_s=timeout))
    _TOOL_TIMEOUT.set(timeout)


def get_tool_timeout() -> int:
    return _TOOL_TIMEOUT.get()


def set_active_thread_id(thread_id: str) -> None:
    _ACTIVE_THREAD_ID.set(thread_id)


def get_active_thread_id() -> str:
    return _ACTIVE_THREAD_ID.get()


def set_effective_context_window(num_ctx: int) -> None:
    _EFFECTIVE_CONTEXT_WINDOW.set(num_ctx)


def get_effective_context_window() -> int:
    return _EFFECTIVE_CONTEXT_WINDOW.get()


def set_stealth_mode(enabled: bool) -> None:  # noqa: FBT001
    _STEALTH_MODE.set(enabled)


def is_stealth_mode() -> bool:
    return _STEALTH_MODE.get()


@tool(response_format="content_and_artifact", parse_docstring=True)
async def rag_search(
    query: str,
    top_k: int | None = None,
    filename: str | None = None,
    extensions: list[str] | None = None,
    path_prefix: str | None = None,
    *,
    expand_neighbors: bool = False,
    runtime: ToolRuntime[Any, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Search the loaded RAG knowledge base for relevant document passages.

    Args:
        query: Search query (keywords, identifiers, or conceptual question).
        top_k: Maximum passages to retrieve (defaults to configured default_top_k, max 50).
        filename: Optional exact filename filter (e.g. "auth.py").
        extensions: Optional file extension filter (e.g. [".py", ".md"]).
        path_prefix: Optional source path prefix filter matching paths listed in
            # ACTIVE RAG KNOWLEDGE BASE (e.g. "/home/user/project/src/auth").
        expand_neighbors: When true, include adjacent chunks before and after each match for broader context.
    """
    mgr = get_rag_manager()
    if mgr is None or mgr.current_database is None:
        raise ToolException(_("No RAG database loaded."))
    if top_k is not None and not 1 <= top_k <= MAX_RAG_SEARCH_TOP_K:
        raise ToolException(
            _("top_k must be between 1 and {max_top_k}, got {top_k}", max_top_k=MAX_RAG_SEARCH_TOP_K, top_k=top_k)
        )
    try:
        results = await mgr.search(
            query,
            top_k,
            filename=filename,
            extensions=extensions,
            path_prefix=path_prefix,
            expand_neighbors=expand_neighbors,
        )
    except RAGError as exc:
        raise ToolException(str(exc)) from exc
    if not results:
        return (
            f"No relevant passages found for query {query!r}. Try broader keywords, synonyms, or remove filters.",
            [],
        )
    formatted = format_rag_results(query, results)
    budget = rag_char_budget(get_effective_context_window())
    if len(formatted) > budget:
        if is_stealth_mode():
            return (format_truncated_rag_results(query, results, budget=budget), results)
        try:
            index_text = await offload_rag_results(
                formatted,
                query=query,
                results=results,
                artifacts_dir=MEMORY_PATH.parent / "artifacts" / "rag",
                tool_call_id=runtime.tool_call_id,
            )
        except OSError as exc:
            raise ToolException(_("Failed to offload RAG results: {exc}", exc=exc)) from exc
        return (index_text, results)
    return (formatted, results)


rag_search.handle_tool_error = True


@tool
async def search_past_conversations(query: str = "", limit: int = 3, session_id: str = "") -> str:
    """Search past conversation sessions and episodic memory by keywords, topics, or dates
    (e.g. '2026-08-21', 'auth', 'database'), or pass session_id to read the full transcript of a specific session.
    """
    if limit <= 0:
        return _("Limit must be greater than 0, got {limit}", limit=limit)
    try:
        if session_id.strip():
            return await asyncio.to_thread(
                get_past_conversation_transcript,
                session_id=session_id,
                db_path=HISTORY_DB_PATH,
                exclude_thread_id=get_active_thread_id(),
            )
        results = await asyncio.to_thread(
            search_past_conversations_in_db,
            query=query,
            db_path=HISTORY_DB_PATH,
            exclude_thread_id=get_active_thread_id(),
            limit=limit,
        )
    except HistoryError as exc:
        return _("Error searching past conversations: {exc}", exc=exc)
    return format_past_conversations_context(results)


@tool
def ask_user(question: str) -> str:
    """Ask the user a brief clarifying question when blocked by missing requirements or ambiguity."""
    _ = question
    return (
        "Autonomous mode (YOLO) is active: the user cannot be prompted. "
        "Proceed using reasonable defaults and state any assumptions in your final response."
    )


BUILTIN_TOOLS: list[BaseTool] = [search_past_conversations]

__all__ = [
    "BUILTIN_TOOLS",
    "MAX_RAG_SEARCH_TOP_K",
    "ask_user",
    "get_active_thread_id",
    "get_effective_context_window",
    "get_rag_manager",
    "get_tool_timeout",
    "is_stealth_mode",
    "rag_search",
    "reset_tool_state",
    "search_past_conversations",
    "set_active_thread_id",
    "set_effective_context_window",
    "set_rag_manager",
    "set_stealth_mode",
    "set_tool_timeout",
]
