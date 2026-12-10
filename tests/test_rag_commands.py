from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from ollama_agent.agent.builtin_tools import get_rag_manager
from ollama_agent.rag import open_rag_session
from ollama_agent.rag.commands import (
    RAGContext,
    add_rag_directory,
    add_rag_file,
    create_rag_database,
    delete_rag_database,
    list_rag_databases,
    load_rag_database,
    show_rag_status,
    unload_rag_database,
)
from ollama_agent.rag.manager import RAGError, RAGManager
from ollama_agent.settings import RAGSettings, Settings


class TestRAGCommands(unittest.IsolatedAsyncioTestCase):
    """Unit tests for RAG command operations, resolution, and session lifecycle."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.rag_dir = Path(self.temp_dir.name)
        self.settings = RAGSettings(
            rag_dir=str(self.rag_dir),
            chunk_size=100,
            chunk_overlap=20,
            embedding_dims=4,
        )
        self.manager = RAGManager(self.settings)
        self.console = Console(file=io.StringIO(), record=True)
        self.ctx = RAGContext(rag_manager=self.manager, console=self.console)

    def tearDown(self) -> None:
        self.manager.unload()
        self.temp_dir.cleanup()

    def test_rag_context_resolve_database(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.list_database_names.return_value = ["docs", "docs_v2", "code"]
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)

        assert ctx.resolve_database("docs") == "docs"
        assert ctx.resolve_database("docs_v2") == "docs_v2"
        assert ctx.resolve_database("code") == "code"

        with pytest.raises(RAGError):
            ctx.resolve_database("nonexistent")

        mock_mgr.list_database_names.return_value = ["alpha_1", "alpha_2"]
        with pytest.raises(RAGError):
            ctx.resolve_database("alpha")

    def test_database_resolution_empty_name_raises(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.list_database_names.return_value = ["docs"]
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)
        with pytest.raises(RAGError, match="cannot be empty"):
            ctx.resolve_database("")
        with pytest.raises(RAGError, match="cannot be empty"):
            ctx.resolve_database("   ")

    def test_rag_command_handlers(self) -> None:
        list_rag_databases(self.ctx)
        assert "No RAG databases found" in self.console.export_text()

        show_rag_status(self.ctx)
        assert "No RAG database is currently loaded" in self.console.export_text()

        with patch("ollama_agent.rag.manager.QdrantClient"):
            create_rag_database(self.ctx, "manual_db")
            load_rag_database(self.ctx, "manual_db")
            assert self.manager.current_database == "manual_db"

            show_rag_status(self.ctx)
            assert "Active RAG database" in self.console.export_text()

            unload_rag_database(self.ctx)
            assert self.manager.current_database is None

            delete_rag_database(self.ctx, "manual_db")
            assert not (self.rag_dir / "manual_db").exists()

    def test_unload_when_not_loaded(self) -> None:
        unload_rag_database(self.ctx)
        assert "No RAG database is currently loaded" in self.console.export_text()

    async def test_add_rag_file_escapes_rich_markup(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.add_file = AsyncMock(return_value={"file": "src/routes/[id]/page.ts", "chunks": 3})
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)
        await add_rag_file(ctx, "src/routes/[id]/page.ts")
        assert "Added to RAG: src/routes/[id]/page.ts (3 chunks)" in self.console.export_text()

    async def test_add_rag_directory_styling(self) -> None:
        mock_mgr = MagicMock()
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)

        # 1. All succeeded -> green checkmark
        mock_mgr.add_directory = AsyncMock(return_value={"added": 3, "skipped": 0, "failed": 0, "truncated": False})
        await add_rag_directory(ctx, "dir")
        assert "✓" in console.export_text()

        # 2. Partial failures -> yellow warning
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(return_value={"added": 2, "skipped": 0, "failed": 1, "truncated": False})
        await add_rag_directory(ctx, "dir")
        assert "⚠" in console.export_text()

        # 3. Total failure -> red cross
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(return_value={"added": 0, "skipped": 0, "failed": 2, "truncated": False})
        await add_rag_directory(ctx, "dir")
        assert "✕" in console.export_text()

        # 4. Truncated at cap with zero failures -> yellow warning + limit notice
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(return_value={"added": 2000, "skipped": 50, "failed": 0, "truncated": True})
        await add_rag_directory(ctx, "dir")
        out = console.export_text()
        assert "⚠" in out
        assert "✓" not in out
        assert "2000" in out

    async def test_open_rag_session_registers_and_cleans_up(self) -> None:
        app_settings = Settings(rag=self.settings)
        self.manager.create_database("session_db")

        async with open_rag_session(app_settings, "session_db", console=self.console) as active_mgr:
            assert active_mgr.current_database == "session_db"
            assert get_rag_manager() is active_mgr

        assert get_rag_manager() is None
        assert active_mgr.current_database is None

        # Exception inside block must still unregister and close cleanly.
        captured_mgr: list[RAGManager] = []

        async def _enter_and_fail() -> None:
            async with open_rag_session(app_settings, "session_db", console=self.console) as mgr:
                captured_mgr.append(mgr)
                assert get_rag_manager() is mgr
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await _enter_and_fail()

        assert get_rag_manager() is None
        assert captured_mgr[0].current_database is None

        # Missing DB raises RAGError and leaves no manager registered.
        async def _open_missing() -> None:
            async with open_rag_session(app_settings, "missing_db", console=self.console):
                pass

        with pytest.raises(RAGError):
            await _open_missing()
        assert get_rag_manager() is None


if __name__ == "__main__":
    unittest.main()
