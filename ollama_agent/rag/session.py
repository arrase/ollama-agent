"""Shared lifecycle context manager and active session state for RAG databases."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass

from rich.console import Console

from ..settings import Settings
from .commands import RAGContext, load_rag_database
from .manager import RAGManager


@dataclass(slots=True)
class _ActiveRAGState:
    manager: RAGManager | None = None


_DEFAULT_RAG_STATE = _ActiveRAGState()
_RAG_STATE: ContextVar[_ActiveRAGState] = ContextVar("ollama_agent_rag_state", default=_DEFAULT_RAG_STATE)


def set_rag_manager(mgr: RAGManager | None) -> None:
    """Set the active RAG manager for the current execution context."""
    _RAG_STATE.get().manager = mgr


def get_rag_manager() -> RAGManager | None:
    """Return the active RAG manager for the current execution context."""
    return _RAG_STATE.get().manager


@contextlib.asynccontextmanager
async def open_rag_session(
    settings: Settings,
    db_name: str,
    *,
    console: Console | None = None,
) -> AsyncIterator[RAGManager]:
    """Open, load, and register a RAG database for the lifetime of an async block."""
    rag_manager = RAGManager(settings.rag)
    rag_ctx = RAGContext(
        rag_manager=rag_manager,
        console=console if console is not None else Console(),
    )
    registered = False
    try:
        await asyncio.to_thread(load_rag_database, rag_ctx, db_name)
        set_rag_manager(rag_manager)
        registered = True
        yield rag_manager
    finally:
        if registered:
            set_rag_manager(None)
        await rag_manager.aclose()
