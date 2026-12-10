"""Shared lifecycle context manager and active session state for RAG databases."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from rich.console import Console

from ..settings import Settings
from .commands import RAGContext, load_rag_database
from .manager import RAGManager

_rag_manager: RAGManager | None = None


def set_rag_manager(mgr: RAGManager | None) -> None:
    """Set the active RAG manager for the current process."""
    global _rag_manager
    _rag_manager = mgr


def get_rag_manager() -> RAGManager | None:
    """Return the active RAG manager, or ``None`` if none is registered."""
    return _rag_manager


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
    previous: RAGManager | None = None
    registered = False
    try:
        await load_rag_database(rag_ctx, db_name)
        previous = get_rag_manager()
        set_rag_manager(rag_manager)
        registered = True
        yield rag_manager
    finally:
        if registered:
            set_rag_manager(previous)
        await rag_manager.aclose()
