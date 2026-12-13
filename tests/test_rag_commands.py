from __future__ import annotations

import contextvars
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from ollama_agent.agent.builtin_tools import get_rag_manager, set_rag_manager
from ollama_agent.rag import (
    list_rag_files as exported_list_rag_files,
)
from ollama_agent.rag import (
    open_rag_session,
)
from ollama_agent.rag import (
    remove_rag_source as exported_remove_rag_source,
)
from ollama_agent.rag.commands import (
    RAGContext,
    add_rag_directory,
    add_rag_file,
    create_rag_database,
    delete_rag_database,
    list_rag_databases,
    list_rag_files,
    load_rag_database,
    remove_rag_source,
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

    async def test_rag_context_aresolve_database(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.list_database_names.return_value = ["docs", "code"]
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)

        assert await ctx.aresolve_database("co") == "code"
        with pytest.raises(RAGError):
            await ctx.aresolve_database("missing")

    async def test_rag_command_handlers(self) -> None:
        await list_rag_databases(self.ctx)
        assert "No RAG databases found" in self.console.export_text()

        show_rag_status(self.ctx)
        assert "No RAG database is currently loaded" in self.console.export_text()

        with patch("ollama_agent.rag.manager.QdrantClient") as mock_qdrant_cls:
            mock_qdrant_cls.return_value.get_collection.return_value = MagicMock(points_count=4)
            await create_rag_database(self.ctx, "manual_db")
            await load_rag_database(self.ctx, "manual_db")
            assert self.manager.current_database == "manual_db"

            await list_rag_databases(self.ctx)
            list_out = self.console.export_text()
            assert "manual_db" in list_out
            assert "4" in list_out

            show_rag_status(self.ctx)
            assert "Active RAG database" in self.console.export_text()

            await unload_rag_database(self.ctx)
            assert self.manager.current_database is None

            await delete_rag_database(self.ctx, "manual_db")
            assert not (self.rag_dir / "manual_db").exists()

    async def test_unload_when_not_loaded(self) -> None:
        await unload_rag_database(self.ctx)
        assert "No RAG database is currently loaded" in self.console.export_text()

    async def test_add_rag_file_added_unchanged_and_escapes_rich_markup(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.add_file = AsyncMock(return_value={"file": "src/routes/[id]/page.ts", "chunks": 3, "unchanged": False})
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)
        await add_rag_file(ctx, "src/routes/[id]/page.ts")
        out_added = self.console.export_text()
        assert "✓" in out_added
        assert "Added to RAG: src/routes/[id]/page.ts (3 chunks)" in out_added

        mock_mgr.add_file = AsyncMock(return_value={"file": "src/routes/[id]/page.ts", "chunks": 3, "unchanged": True})
        await add_rag_file(ctx, "src/routes/[id]/page.ts")
        out_unchanged = self.console.export_text()
        assert "•" in out_unchanged
        assert "Unchanged in RAG: src/routes/[id]/page.ts (3 chunks)" in out_unchanged

    async def test_add_rag_directory_styling_unchanged_and_prune(self) -> None:
        mock_mgr = MagicMock()
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)

        # 1. All succeeded -> green checkmark, returns True, omits pruned when prune=False and pruned=0
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 3, "unchanged": 1, "skipped": 0, "failed": 0, "pruned": 0, "truncated": False}
        )
        added = await add_rag_directory(ctx, "dir")
        mock_mgr.add_directory.assert_awaited_once_with("dir", prune=False)
        assert added is True
        out = console.export_text()
        assert "✓" in out
        assert "unchanged: 1" in out
        assert "pruned:" not in out

        # 2. Partial failures -> yellow warning, returns True
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 2, "unchanged": 0, "skipped": 0, "failed": 1, "pruned": 0, "truncated": False}
        )
        added = await add_rag_directory(ctx, "dir")
        assert added is True
        assert "⚠" in console.export_text()

        # 3. Failures with unchanged files present -> NOT total failure (yellow warning, returns True)
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 0, "unchanged": 2, "skipped": 0, "failed": 1, "pruned": 0, "truncated": False}
        )
        added = await add_rag_directory(ctx, "dir")
        assert added is True
        assert "⚠" in console.export_text()

        # 4. Total failure (added == 0 and unchanged == 0 and failed > 0) -> red cross, returns False
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 0, "unchanged": 0, "skipped": 0, "failed": 2, "pruned": 0, "truncated": False}
        )
        added = await add_rag_directory(ctx, "dir")
        assert added is False
        assert "✕" in console.export_text()

        # 5. Truncated at cap with zero failures -> yellow warning + limit notice, returns True
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 2000, "unchanged": 0, "skipped": 50, "failed": 0, "pruned": 0, "truncated": True}
        )
        added = await add_rag_directory(ctx, "dir")
        assert added is True
        out = console.export_text()
        assert "⚠" in out
        assert "✓" not in out
        assert "2000" in out

        # 6. Prune enabled -> forwards prune=True and shows pruned count in summary
        console = Console(file=io.StringIO(), record=True)
        ctx = RAGContext(rag_manager=mock_mgr, console=console)
        mock_mgr.add_directory = AsyncMock(
            return_value={"added": 1, "unchanged": 4, "skipped": 0, "failed": 0, "pruned": 2, "truncated": False}
        )
        added = await add_rag_directory(ctx, "dir", prune=True)
        mock_mgr.add_directory.assert_awaited_once_with("dir", prune=True)
        assert added is True
        out = console.export_text()
        assert "✓" in out
        assert "unchanged: 4" in out
        assert "pruned: 2" in out

    async def test_model_mismatch_warning_on_load_and_status(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.list_database_names.return_value = ["docs_db"]
        mock_mgr.aload_database = AsyncMock()
        mock_mgr.current_database = "docs_db"
        mock_mgr.model_mismatch_warning = "Database 'docs_db' uses [old-embed], current is [new-embed]."
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)

        await load_rag_database(ctx, "docs_db")
        load_out = self.console.export_text()
        assert "Loaded RAG database: docs_db" in load_out
        assert "⚠" in load_out
        assert "[old-embed]" in load_out

        show_rag_status(ctx)
        status_out = self.console.export_text()
        assert "Active RAG database: docs_db" in status_out
        assert "⚠" in status_out
        assert "[new-embed]" in status_out

        mock_mgr.model_mismatch_warning = None
        show_rag_status(ctx)
        clean_out = self.console.export_text()
        assert "Active RAG database: docs_db" in clean_out
        assert "⚠" not in clean_out

    async def test_list_rag_files_and_remove_rag_source(self) -> None:
        assert exported_list_rag_files is list_rag_files
        assert exported_remove_rag_source is remove_rag_source

        mock_mgr = MagicMock()
        mock_mgr.alist_sources = AsyncMock(return_value=[])
        ctx = RAGContext(rag_manager=mock_mgr, console=self.console)

        await list_rag_files(ctx)
        assert "No indexed files in active RAG database." in self.console.export_text()

        mock_mgr.alist_sources = AsyncMock(
            return_value=[
                {"source": "/repo/docs/guide.md", "filename": "guide.md", "chunks": 7},
                {"source": "/repo/src/[id]/page.ts", "filename": "page.ts", "chunks": 2},
            ]
        )
        await list_rag_files(ctx)
        table_out = self.console.export_text()
        assert "/repo/docs/guide.md" in table_out
        assert "/repo/src/[id]/page.ts" in table_out
        assert "7" in table_out
        assert "2" in table_out

        mock_mgr.aremove_source = AsyncMock(return_value=5)
        await remove_rag_source(ctx, "/repo/src/[id]/page.ts")
        mock_mgr.aremove_source.assert_awaited_once_with("/repo/src/[id]/page.ts")
        rm_out = self.console.export_text()
        assert "✓" in rm_out
        assert "Removed from RAG: /repo/src/[id]/page.ts (5 chunks)" in rm_out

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

    async def test_open_rag_session_restores_previous_manager_and_shares_across_contexts(self) -> None:
        app_settings = Settings(rag=self.settings)
        self.manager.create_database("outer_db")
        self.manager.create_database("inner_db")

        # Process-wide state must be visible across copied ContextVars contexts (e.g. Textual workers).
        set_rag_manager(self.manager)
        try:
            ctx_copy = contextvars.copy_context()
            assert ctx_copy.run(get_rag_manager) is self.manager

            async with open_rag_session(app_settings, "outer_db", console=self.console) as outer_mgr:
                assert get_rag_manager() is outer_mgr
                assert ctx_copy.run(get_rag_manager) is outer_mgr

                async with open_rag_session(app_settings, "inner_db", console=self.console) as inner_mgr:
                    assert get_rag_manager() is inner_mgr

                assert get_rag_manager() is outer_mgr
                assert inner_mgr.current_database is None

                # Failed nested session must not clobber the outer manager.
                async def _open_missing() -> None:
                    async with open_rag_session(app_settings, "missing_db", console=self.console):
                        pass

                with pytest.raises(RAGError):
                    await _open_missing()
                assert get_rag_manager() is outer_mgr

            assert get_rag_manager() is self.manager
        finally:
            set_rag_manager(None)


if __name__ == "__main__":
    unittest.main()
