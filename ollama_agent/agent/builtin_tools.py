"""Built-in tools and shared runtime state."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool

from ..i18n import _
from ..rag import RAGError, get_rag_manager, set_rag_manager
from ..settings import HISTORY_DB_PATH
from .episodic_memory import (
    HistoryError,
    format_past_conversations_context,
    get_past_conversation_transcript,
    search_past_conversations_in_db,
)

_TOOL_TIMEOUT: ContextVar[int] = ContextVar("ollama_agent_tool_timeout", default=30)
_ACTIVE_THREAD_ID: ContextVar[str] = ContextVar("ollama_agent_active_thread_id", default="")


def reset_tool_state() -> None:
    """Reset the active runtime tool state back to defaults."""
    _TOOL_TIMEOUT.set(30)
    _ACTIVE_THREAD_ID.set("")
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


@tool
async def rag_search(
    query: str,
    top_k: int | None = None,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str | ToolMessage:
    """Search the loaded RAG database for relevant document chunks."""
    mgr = get_rag_manager()
    if mgr is None:
        return ToolMessage(
            content=_("No RAG database loaded."),
            tool_call_id=tool_call_id,
            name="rag_search",
            status="error",
        )
    try:
        results = await mgr.search(query, top_k)
    except RAGError as exc:
        return ToolMessage(
            content=str(exc),
            tool_call_id=tool_call_id,
            name="rag_search",
            status="error",
        )
    context_parts = [f"[{_('Source:')} {r['source']}]\n{r['content']}" for r in results]
    return "\n\n---\n\n".join(context_parts)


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
    "ask_user",
    "get_active_thread_id",
    "get_rag_manager",
    "get_tool_timeout",
    "rag_search",
    "reset_tool_state",
    "search_past_conversations",
    "set_active_thread_id",
    "set_rag_manager",
    "set_tool_timeout",
]
