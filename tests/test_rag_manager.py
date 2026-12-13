from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import ollama
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, NearestQuery, PointStruct, VectorParams

from ollama_agent.rag.manager import (
    MAX_INDEXED_FILES,
    MAX_RAG_FILE_SIZE,
    SUPPORTED_RAG_EXTENSIONS,
    SUPPORTED_RAG_FILENAMES,
    RAGError,
    RAGManager,
    _validate_name,
)
from ollama_agent.rag.retrieval import generate_point_id
from ollama_agent.settings import RAGSettings


def _build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a minimal valid PDF containing one page per entry in *pages_text*."""
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = stream
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _mock_qdrant_client() -> MagicMock:
    """Create a MagicMock Qdrant client with empty scroll results by default."""
    client = MagicMock()
    client.scroll.return_value = ([], None)
    return client


class TestRAGManager(unittest.IsolatedAsyncioTestCase):
    """Unit and real local-Qdrant integration tests for RAGManager."""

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

    def tearDown(self) -> None:
        self.manager.unload()
        self.temp_dir.cleanup()

    def test_rag_manager_defers_embedder_client(self) -> None:
        assert self.manager._ollama_client is None
        assert self.manager.model_mismatch_warning is None
        assert self.manager.collection_metadata == {}

    def test_reexports_from_manager(self) -> None:
        assert MAX_INDEXED_FILES == 2000
        assert MAX_RAG_FILE_SIZE == 10 * 1024 * 1024
        assert ".pdf" in SUPPORTED_RAG_EXTENSIONS
        assert "dockerfile" in SUPPORTED_RAG_FILENAMES
        assert issubclass(RAGError, RuntimeError)

    def test_validate_database_name(self) -> None:
        assert _validate_name("docs_v1") == "docs_v1"
        with pytest.raises(RAGError):
            _validate_name("invalid name with spaces")

    def test_generate_point_id_deterministic(self) -> None:
        id1 = generate_point_id("/path/to/file.py", 0)
        id2 = generate_point_id("/path/to/file.py", 0)
        id3 = generate_point_id("/path/to/file.py", 1)

        assert id1 == id2
        assert id1 != id3

    def test_database_crud(self) -> None:
        with patch("ollama_agent.rag.manager.QdrantClient") as mock_qdrant_cls:
            mock_client = _mock_qdrant_client()
            mock_qdrant_cls.return_value = mock_client

            name = self.manager.create_database("knowledge")
            assert name == "knowledge"
            assert (self.rag_dir / "knowledge").exists()
            mock_qdrant_cls.assert_called_with(
                path=str(self.rag_dir / "knowledge"),
                force_disable_check_same_thread=True,
            )
            mock_client.create_collection.assert_called_once()
            mock_client.create_payload_index.assert_called_once()
            mock_client.update_collection.assert_called_once()

            with pytest.raises(RAGError):
                self.manager.create_database("knowledge")

            dbs = self.manager.list_databases()
            assert dbs == [{"name": "knowledge", "chunks": None, "active": False}]
            assert self.manager.list_database_names() == ["knowledge"]

            self.manager.load_database("knowledge")
            assert self.manager.current_database == "knowledge"
            mock_qdrant_cls.assert_called_with(
                path=str(self.rag_dir / "knowledge"),
                force_disable_check_same_thread=True,
            )

            self.manager.unload()
            assert self.manager.current_database is None

            self.manager.delete_database("knowledge")
            assert not (self.rag_dir / "knowledge").exists()

            with pytest.raises(RAGError):
                self.manager.delete_database("knowledge")

    def test_create_database_sync_rejects_auto_dims(self) -> None:
        auto_mgr = RAGManager(RAGSettings(rag_dir=str(self.rag_dir), embedding_dims="auto"))
        with pytest.raises(RAGError, match="acreate_database"):
            auto_mgr.create_database("auto_db")

    def test_create_database_error_cleans_up_client_before_rmtree(self) -> None:
        calls: list[str] = []
        mock_client = _mock_qdrant_client()
        mock_client.create_collection.side_effect = RuntimeError("collection creation failed")
        mock_client.close.side_effect = lambda: calls.append("close")

        def fake_rmtree(*_args: object, **_kwargs: object) -> None:
            calls.append("rmtree")

        with (
            patch("ollama_agent.rag.manager.QdrantClient", return_value=mock_client),
            patch("ollama_agent.rag.manager.shutil.rmtree", side_effect=fake_rmtree),
            pytest.raises(RAGError),
        ):
            self.manager.create_database("fail_db")

        assert "close" in calls
        assert "rmtree" in calls
        assert calls.index("close") < calls.index("rmtree")

    def test_create_database_client_init_error_removes_directory(self) -> None:
        with (
            patch("ollama_agent.rag.manager.QdrantClient", side_effect=RuntimeError("open failed")),
            pytest.raises(RAGError, match="open failed"),
        ):
            self.manager.create_database("init_fail_db")

        assert not (self.rag_dir / "init_fail_db").exists()

    def test_create_database_base_exception_cleans_up_and_reraises(self) -> None:
        calls: list[str] = []
        mock_client = _mock_qdrant_client()
        mock_client.create_collection.side_effect = KeyboardInterrupt()
        mock_client.close.side_effect = lambda: calls.append("close")

        with (
            patch("ollama_agent.rag.manager.QdrantClient", return_value=mock_client),
            pytest.raises(KeyboardInterrupt),
        ):
            self.manager.create_database("interrupted_db")

        assert calls == ["close"]
        assert not (self.rag_dir / "interrupted_db").exists()

    def test_load_database_same_db_is_noop_and_failure_preserves_previous(self) -> None:
        (self.rag_dir / "db_a").mkdir()
        (self.rag_dir / "db_b").mkdir()
        client_a = _mock_qdrant_client()
        client_b = _mock_qdrant_client()

        with patch("ollama_agent.rag.manager.QdrantClient", return_value=client_a) as mock_cls:
            self.manager.load_database("db_a")
            assert self.manager.current_database == "db_a"
            assert mock_cls.call_count == 1

            # Reloading the already-active database must not open a second client or close the active one.
            self.manager.load_database("db_a")
            assert mock_cls.call_count == 1
            client_a.close.assert_not_called()

        # Failing to open db_b must leave db_a intact and open.
        with (
            patch("ollama_agent.rag.manager.QdrantClient", side_effect=RuntimeError("corrupt db")),
            pytest.raises(RAGError, match="corrupt db"),
        ):
            self.manager.load_database("db_b")

        assert self.manager.current_database == "db_a"
        assert self.manager._client is client_a
        client_a.close.assert_not_called()

        # Successfully switching to db_b opens db_b first, then closes db_a.
        events: list[str] = []
        client_a.close.side_effect = lambda: events.append("close_a")

        def open_b(*_args: object, **_kwargs: object) -> MagicMock:
            events.append("open_b")
            return client_b

        with patch("ollama_agent.rag.manager.QdrantClient", side_effect=open_b):
            self.manager.load_database("db_b")

        assert events == ["open_b", "close_a"]
        assert self.manager.current_database == "db_b"
        assert self.manager._client is client_b

    def test_unload_clears_state_even_when_close_raises(self) -> None:
        mock_qdrant = _mock_qdrant_client()
        mock_qdrant.close.side_effect = RuntimeError("close error")
        self.manager._client = mock_qdrant
        self.manager._current_db = "open_db"
        self.manager._collection_metadata = {"schema_version": 2}
        self.manager._model_mismatch_warning = "mismatch"
        self.manager._manifest_cache = [{"source": "/a.txt", "filename": "a.txt", "chunks": 1}]

        with pytest.raises(RuntimeError, match="close error"):
            self.manager.unload()

        assert self.manager._client is None
        assert self.manager.current_database is None
        assert self.manager.collection_metadata == {}
        assert self.manager.model_mismatch_warning is None
        assert self.manager._manifest_cache is None

    async def test_aclose_releases_embedder_even_when_unload_raises(self) -> None:
        mock_qdrant = _mock_qdrant_client()
        mock_qdrant.close.side_effect = RuntimeError("qdrant close failed")
        mock_ollama = AsyncMock()
        self.manager._client = mock_qdrant
        self.manager._current_db = "open_db"
        self.manager._ollama_client = mock_ollama

        with pytest.raises(RuntimeError, match="qdrant close failed"):
            await self.manager.aclose()

        mock_ollama.close.assert_awaited_once()
        assert self.manager._client is None
        assert self.manager.current_database is None
        assert self.manager._ollama_client is None

    async def test_aclose_releases_qdrant_and_embedder_clients(self) -> None:
        mock_qdrant = _mock_qdrant_client()
        mock_ollama = AsyncMock()
        self.manager._client = mock_qdrant
        self.manager._current_db = "open_db"
        self.manager._ollama_client = mock_ollama

        await self.manager.aclose()

        mock_qdrant.close.assert_called_once()
        mock_ollama.close.assert_awaited_once()
        assert self.manager._client is None
        assert self.manager.current_database is None
        assert self.manager._ollama_client is None

    async def test_add_file_and_search_validation_and_malformed_payloads(self) -> None:
        doc = self.rag_dir / "doc.txt"
        doc.write_text("LangChain and LangGraph are framework libraries for building agents.", encoding="utf-8")

        mock_client = _mock_qdrant_client()
        mock_hit = MagicMock()
        mock_hit.payload = {
            "content": "LangChain and LangGraph are framework libraries",
            "source": str(doc),
            "filename": "doc.txt",
        }
        mock_hit.score = 0.92
        mock_client.query_points.return_value = MagicMock(points=[mock_hit])

        self.manager._client = mock_client
        self.manager._current_db = "test_db"

        with patch.object(RAGManager, "_embed_texts", AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])):
            res = await self.manager.add_file(str(doc))
            assert res == {"file": str(doc.resolve()), "chunks": 1, "unchanged": False}
            mock_client.upsert.assert_called_once()

            hits = await self.manager.search("LangGraph")
            assert hits == [
                {
                    "content": "LangChain and LangGraph are framework libraries",
                    "filename": "doc.txt",
                    "source": str(doc),
                    "score": 0.92,
                }
            ]

            with pytest.raises(RAGError):
                await self.manager.search("   ")

            with pytest.raises(RAGError):
                await self.manager.search("LangGraph", top_k=0)

            mock_hit_none = MagicMock(payload=None, score=0.5, id="pt1")
            mock_client.query_points.return_value = MagicMock(points=[mock_hit_none])
            with pytest.raises(RAGError):
                await self.manager.search("LangGraph")

    async def test_malformed_payload_raises_rag_error(self) -> None:
        self.manager._current_db = "db"
        client = _mock_qdrant_client()
        hit = MagicMock()
        hit.payload = {"content": "c"}  # missing filename and source
        hit.id = 1
        hit.score = 0.5
        client.query_points.return_value = MagicMock(points=[hit])
        self.manager._client = client
        with (
            patch.object(RAGManager, "_embed_texts", AsyncMock(return_value=[[0.0, 0.0, 0.0, 0.0]])),
            pytest.raises(RAGError),
        ):
            await self.manager.search("q")

    async def test_add_file_rejects_unsupported_extension_and_empty_file(self) -> None:
        doc = self.rag_dir / "data.xyz"
        doc.write_text("content", encoding="utf-8")
        empty = self.rag_dir / "empty.txt"
        empty.write_text("   \n", encoding="utf-8")
        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "test_db"

        with pytest.raises(RAGError, match="Unsupported file type"):
            await self.manager.add_file(str(doc))
        with pytest.raises(RAGError, match="File is empty"):
            await self.manager.add_file(str(empty))

    async def test_add_file_keeps_points_when_embeddings_fail(self) -> None:
        doc = self.rag_dir / "doc.txt"
        doc.write_text("Some content for indexing.", encoding="utf-8")
        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "test_db"

        with (
            patch.object(RAGManager, "_delete_source_points") as mock_delete,
            patch.object(RAGManager, "_embed_texts", AsyncMock(side_effect=RAGError("Ollama down"))),
        ):
            with pytest.raises(RAGError):
                await self.manager.add_file(str(doc))
            mock_delete.assert_not_called()

    async def test_add_directory_prunes_excluded_dirs_and_indexes_extensionless(self) -> None:
        sub_dir = self.rag_dir / "project_tree"
        sub_dir.mkdir()
        (sub_dir / "app.py").write_text("def run(): return 1", encoding="utf-8")
        (sub_dir / "Dockerfile").write_text("FROM python:3.11\n", encoding="utf-8")
        (sub_dir / "Makefile").write_text("test:\n\tpytest\n", encoding="utf-8")
        for excluded in (".git", ".venv", "node_modules", "__pycache__", "build", "dist", "site"):
            excluded_dir = sub_dir / excluded
            excluded_dir.mkdir()
            (excluded_dir / "ignored.py").write_text("print('never index me')", encoding="utf-8")

        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "prune_db"

        with patch.object(
            RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[0.1, 0.2, 0.3, 0.4]] * len(texts))
        ):
            res = await self.manager.add_directory(str(sub_dir))

        assert res == {"added": 3, "unchanged": 0, "failed": 0, "skipped": 0, "pruned": 0, "truncated": False}

    async def test_add_directory_skips_symlinked_files_and_dirs(self) -> None:
        outside_dir = self.rag_dir / "outside"
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("secret outside content", encoding="utf-8")

        sub_dir = self.rag_dir / "repo_tree"
        sub_dir.mkdir()
        (sub_dir / "real.txt").write_text("real file content", encoding="utf-8")
        (sub_dir / "link.txt").symlink_to(outside_file)
        (sub_dir / "link_dir").symlink_to(outside_dir, target_is_directory=True)

        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "symlink_db"

        with patch.object(
            RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[0.1, 0.2, 0.3, 0.4]] * len(texts))
        ):
            res = await self.manager.add_directory(str(sub_dir))

        assert res == {"added": 1, "unchanged": 0, "failed": 0, "skipped": 0, "pruned": 0, "truncated": False}

    async def test_add_directory_and_errors(self) -> None:
        sub_dir = self.rag_dir / "docs_dir"
        sub_dir.mkdir()
        f1 = sub_dir / "file1.md"
        f1.write_text("# Doc 1\nSome useful content.", encoding="utf-8")
        f2 = sub_dir / "file2.py"
        f2.write_text("def hello(): return 'world'", encoding="utf-8")
        f_empty = sub_dir / "empty.txt"
        f_empty.write_text("   \n", encoding="utf-8")
        f_corrupt = sub_dir / "corrupt.txt"
        f_corrupt.write_bytes(b"\x80\x81\x82")

        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "dir_db"

        with patch.object(
            RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[0.1, 0.2, 0.3, 0.4]] * len(texts))
        ):
            res = await self.manager.add_directory(str(sub_dir))
            assert res == {"added": 2, "unchanged": 0, "skipped": 1, "failed": 1, "pruned": 0, "truncated": False}

        with pytest.raises(RAGError):
            await self.manager.add_directory(str(self.rag_dir / "nonexistent_dir"))

        with pytest.raises(RAGError):
            await self.manager.add_directory(str(f1))

        with patch.object(RAGManager, "_embed_texts", AsyncMock(side_effect=RAGError("Ollama connection failed"))):
            results = await self.manager.add_directory(str(sub_dir))
        assert results["failed"] == 3  # 1 corrupt load + 2 files in failed embed batch

        self.manager.unload()
        with pytest.raises(RAGError):
            await self.manager.add_file(str(f1))

    async def test_delete_source_points(self) -> None:
        mock_client = _mock_qdrant_client()
        self.manager._client = mock_client
        self.manager._manifest_cache = [{"source": "/path/to/file.py", "filename": "file.py", "chunks": 1}]
        await self.manager._delete_source_points(mock_client, "/path/to/file.py")
        mock_client.delete.assert_called_once()
        assert self.manager._manifest_cache is None

        # Stale client reference after unload/reload raises RAGError instead of touching a closed client.
        self.manager._client = None
        with pytest.raises(RAGError, match="Active RAG database changed"):
            await self.manager._delete_source_points(mock_client, "/path/to/file.py")

    async def test_embed_texts_batching_and_validation_errors(self) -> None:
        texts = [f"Text chunk {i}" for i in range(250)]
        mock_response = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]] * 100)
        mock_response_rem = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]] * 50)
        self.manager._ollama_client = AsyncMock()
        self.manager._ollama_client.embed.side_effect = [
            mock_response,
            mock_response,
            mock_response_rem,
        ]

        embeddings = await self.manager._embed_texts(texts)
        assert len(embeddings) == 250
        assert self.manager._ollama_client.embed.call_count == 3
        for call in self.manager._ollama_client.embed.call_args_list:
            assert call.kwargs["dimensions"] == 4

        # Empty list returns immediately without touching Ollama
        assert await self.manager._embed_texts([]) == []
        assert self.manager._ollama_client.embed.call_count == 3

        # Wrong vector count
        self.manager._ollama_client.embed.side_effect = None
        self.manager._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]])
        with pytest.raises(RAGError, match="returned 1 vectors for 2 inputs"):
            await self.manager._embed_texts(["a", "b"])

        # Wrong embedding dimension
        self.manager._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2]])
        with pytest.raises(RAGError, match="dimension mismatch"):
            await self.manager._embed_texts(["a"])

        # Auto dims without loaded DB passes dimensions=None, infers dims, and rejects empty/inconsistent vectors
        auto_mgr = RAGManager(RAGSettings(rag_dir=str(self.rag_dir), embedding_dims="auto"))
        auto_mgr._ollama_client = AsyncMock()
        auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2, 0.3]])
        inferred = await auto_mgr._embed_texts(["hello"])
        assert inferred == [[0.1, 0.2, 0.3]]
        assert auto_mgr._ollama_client.embed.call_args.kwargs["dimensions"] is None

        auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[]])
        with pytest.raises(RAGError, match="Could not detect embedding dimensions"):
            await auto_mgr._embed_texts(["hello"])

        auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2], [0.1, 0.2, 0.3]])
        with pytest.raises(RAGError, match="dimension mismatch"):
            await auto_mgr._embed_texts(["a", "b"])

        # Auto dims + no loaded DB + wrong vector count
        auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2, 0.3]])
        with pytest.raises(RAGError, match="returned 1 vectors for 2 inputs"):
            await auto_mgr._embed_texts(["a", "b"])

        # Auto dims + multi-batch (>100 texts) where batch 2 changes dimensionality
        auto_mgr._ollama_client.embed.side_effect = [
            MagicMock(embeddings=[[0.1, 0.2, 0.3]] * 100),
            MagicMock(embeddings=[[0.1, 0.2]] * 5),
        ]
        with pytest.raises(RAGError, match=r"text 100: got 2, expected 3"):
            await auto_mgr._embed_texts([f"chunk {i}" for i in range(105)])

        # Auto dims + loaded DB + wrong vector count and heterogeneous lengths within a batch
        await self.manager.acreate_database("auto_batch_err_db")
        try:
            await auto_mgr.aload_database("auto_batch_err_db")
            auto_mgr._ollama_client.embed.side_effect = None
            auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1] * 4])
            with pytest.raises(RAGError, match="returned 1 vectors for 2 inputs"):
                await auto_mgr._embed_texts(["a", "b"])

            auto_mgr._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1] * 4, [0.1] * 2])
            with pytest.raises(RAGError, match=r"text 1: got 2, expected 4"):
                await auto_mgr._embed_texts(["a", "b"])
        finally:
            await auto_mgr.aclose()

    async def test_add_directory_cap_counts_remaining_skipped_and_sets_truncated(self) -> None:
        sub_dir = self.rag_dir / "cap_dir"
        sub_dir.mkdir()
        (sub_dir / "00_ignored.bin").write_bytes(b"\x00\x01")
        (sub_dir / "01_a.md").write_text("# A", encoding="utf-8")
        (sub_dir / "02_b.md").write_text("# B", encoding="utf-8")
        (sub_dir / "03_c.md").write_text("# C", encoding="utf-8")

        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "cap_db"

        with (
            patch("ollama_agent.rag.manager.MAX_INDEXED_FILES", 1),
            patch.object(RAGManager, "_embed_texts", AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])),
            patch("ollama_agent.rag.manager.logger.warning") as mock_warn,
        ):
            results = await self.manager.add_directory(str(sub_dir))

        assert results == {"added": 1, "unchanged": 0, "failed": 0, "skipped": 3, "pruned": 0, "truncated": True}
        mock_warn.assert_called_once()

    async def test_real_qdrant_local_lifecycle_search_threshold_and_delete(self) -> None:
        """Integration test against real local-mode Qdrant (mocking only Ollama embeddings)."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp)
            alpha_file = docs_dir / "alpha.md"
            beta_file = docs_dir / "beta.md"
            alpha_file.write_text("Alpha architecture guide for vector search.", encoding="utf-8")
            beta_file.write_text("Beta unrelated culinary recipe notes.", encoding="utf-8")

            async def fake_embed(texts: list[str]) -> list[list[float]]:
                return [
                    [1.0, 0.0, 0.0, 0.0] if ("Alpha" in t or "vector" in t) else [0.0, 1.0, 0.0, 0.0] for t in texts
                ]

            await self.manager.acreate_database("real_db")
            await self.manager.aload_database("real_db")
            assert self.manager.current_database == "real_db"

            with patch.object(RAGManager, "_embed_texts", side_effect=fake_embed):
                add_alpha = await self.manager.add_file(str(alpha_file))
                assert add_alpha == {"file": str(alpha_file.resolve()), "chunks": 1, "unchanged": False}
                await self.manager.add_file(str(beta_file))
                # Re-indexing alpha_file unchanged returns unchanged=True without duplicating points.
                repeat_alpha = await self.manager.add_file(str(alpha_file))
                assert repeat_alpha == {"file": str(alpha_file.resolve()), "chunks": 1, "unchanged": True}

                # Reloading the already-loaded database on real Qdrant must short-circuit without portalocker conflict.
                await self.manager.aload_database("real_db")

                # Concurrent cross-thread operations must succeed safely under the client lock.
                concurrent_results = await asyncio.gather(
                    self.manager.search("vector search", top_k=5),
                    self.manager.search("recipe", top_k=5),
                    self.manager.alist_databases(),
                )
                assert len(concurrent_results[0]) == 2
                assert len(concurrent_results[1]) == 2
                assert concurrent_results[2] == [{"name": "real_db", "chunks": 2, "active": True}]

                # Dense mode returns cosine similarities ordered by vector similarity.
                dense_hits = await self.manager.search("vector search", top_k=5, retrieval_mode="dense")
                assert len(dense_hits) == 2
                assert dense_hits[0]["filename"] == "alpha.md"
                assert dense_hits[0]["source"] == str(alpha_file.resolve())
                assert dense_hits[0]["content"] == "Alpha architecture guide for vector search."
                assert dense_hits[0]["score"] > 0.99
                assert dense_hits[1]["filename"] == "beta.md"
                assert dense_hits[1]["score"] < 0.01

                # Explicit score_threshold filters out orthogonal/low-similarity hits in hybrid & dense modes.
                self.settings.score_threshold = 0.5
                filtered_hybrid = await self.manager.search("vector search", top_k=5, retrieval_mode="hybrid")
                assert len(filtered_hybrid) == 1
                assert filtered_hybrid[0]["filename"] == "alpha.md"

            await self.manager.adelete_database("real_db")
            assert self.manager.current_database is None
            assert not (self.rag_dir / "real_db").exists()
            await self.manager.aclose()

    async def test_reindex_preserves_old_chunks_on_upsert_failure_and_prunes_stale_chunks(self) -> None:
        """Upsert runs before deleting stale chunks, so upsert failure preserves old chunks."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp) / "guide.md"
            doc.write_text(" ".join(f"OriginalChunkToken{i:03d}" for i in range(30)), encoding="utf-8")

            await self.manager.acreate_database("atomic_db")
            await self.manager.aload_database("atomic_db")

            with patch.object(
                RAGManager,
                "_embed_texts",
                AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts)),
            ):
                initial = await self.manager.add_file(str(doc))
                assert initial["chunks"] > 1

                # Re-index fails during upsert: old chunks must remain intact.
                doc.write_text("Updated single short chunk.", encoding="utf-8")
                assert self.manager._client is not None
                with (
                    patch.object(self.manager._client, "upsert", side_effect=RuntimeError("disk full")),
                    pytest.raises(RAGError, match="disk full"),
                ):
                    await self.manager.add_file(str(doc))

                dbs_after_fail = await self.manager.alist_databases()
                assert dbs_after_fail == [{"name": "atomic_db", "chunks": initial["chunks"], "active": True}]
                self.settings.max_chunks_per_source = 10
                hits_after_fail = await self.manager.search("OriginalChunkToken", top_k=10)
                assert len(hits_after_fail) == initial["chunks"]
                assert all("OriginalChunkToken" in h["content"] for h in hits_after_fail)

                # Subsequent successful re-index with fewer chunks overwrites chunk 0 and prunes stale chunks.
                updated = await self.manager.add_file(str(doc))
                assert updated["chunks"] == 1
                assert updated["unchanged"] is False
                dbs_after_ok = await self.manager.alist_databases()
                assert dbs_after_ok == [{"name": "atomic_db", "chunks": 1, "active": True}]
                hits_after_ok = await self.manager.search("Updated", top_k=10)
                assert len(hits_after_ok) == 1
                assert hits_after_ok[0]["content"] == "Updated single short chunk."

            await self.manager.aclose()

    async def test_auto_dims_acreate_database_and_matryoshka_passthrough(self) -> None:
        """Real QdrantLocal test for embedding_dims='auto' probe and Matryoshka dimensions= pass-through."""
        # 1. Auto-detect native dimensions (6) by probing /api/embed during acreate_database
        auto_mgr = RAGManager(
            RAGSettings(
                rag_dir=str(self.rag_dir),
                embedder_model="embeddinggemma-2:740m",
                embedding_dims="auto",
            )
        )
        try:
            mock_probe = AsyncMock()
            mock_probe.embed.return_value = MagicMock(embeddings=[[0.1] * 6])
            auto_mgr._ollama_client = mock_probe

            await auto_mgr.acreate_database("auto_db")
            mock_probe.embed.assert_awaited_once_with(model="embeddinggemma-2:740m", input="probe")
            await auto_mgr.aload_database("auto_db")
            assert auto_mgr.collection_metadata["embedding_dims"] == 6
            assert auto_mgr.collection_metadata["schema_version"] == 2

            # Empty probe response raises a clear RAGError without creating the directory.
            for empty_vecs in ([], [[]]):
                mock_probe.embed.return_value = MagicMock(embeddings=empty_vecs)
                with pytest.raises(RAGError, match="Could not detect embedding dimensions"):
                    await auto_mgr.acreate_database("empty_probe_db")
                assert not (self.rag_dir / "empty_probe_db").exists()

            # Transport/API error during probe translates to RAGError.
            mock_probe.embed.side_effect = httpx.ConnectError("refused")
            with pytest.raises(RAGError, match="Failed to generate embeddings"):
                await auto_mgr.acreate_database("err_probe_db")
            assert not (self.rag_dir / "err_probe_db").exists()
        finally:
            await auto_mgr.aclose()

        # 2. Matryoshka truncation: explicit embedding_dims=256 passed directly to /api/embed
        mrl_mgr = RAGManager(
            RAGSettings(
                rag_dir=str(self.rag_dir),
                embedder_model="embeddinggemma-2:740m",
                embedding_dims=256,
            )
        )
        doc = self.rag_dir / "mrl.txt"
        doc.write_text("Matryoshka truncated embeddings work cleanly.", encoding="utf-8")
        try:
            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = lambda **kw: MagicMock(
                embeddings=[[0.25] * kw["dimensions"]] * len(kw["input"])
            )
            mrl_mgr._ollama_client = mock_ollama

            # Creating an empty DB with explicit int dims must NOT probe Ollama.
            await mrl_mgr.acreate_database("mrl_db")
            mock_ollama.embed.assert_not_awaited()
            await mrl_mgr.aload_database("mrl_db")

            await mrl_mgr.add_file(str(doc))
            await mrl_mgr.search("Matryoshka")

            # dimensions=256 passed directly to both embed calls.
            assert mock_ollama.embed.await_count == 2
            for call in mock_ollama.embed.call_args_list:
                assert call.kwargs["dimensions"] == 256
        finally:
            await mrl_mgr.aclose()

    async def test_metadata_persistence_model_mismatch_and_dim_mismatch(self) -> None:
        """Verify persisted metadata, model mismatch warning, and explicit dimension mismatch error."""
        await self.manager.acreate_database("meta_db")
        await self.manager.aload_database("meta_db")

        meta = self.manager.collection_metadata
        assert meta["schema_version"] == 2
        assert meta["embedder_model"] == "embeddinggemma-2:740m"
        assert meta["embedding_dims"] == 4
        assert meta["chunk_size"] == 100
        assert meta["chunk_overlap"] == 20
        assert meta["query_prefix"] == "{text}"
        assert meta["document_prefix"] == "{text}"
        assert self.manager.model_mismatch_warning is None
        await self.manager.aunload()

        # Reload with different embedder_model -> non-blocking warning set and logged
        diff_model_mgr = RAGManager(
            RAGSettings(
                rag_dir=str(self.rag_dir),
                embedder_model="nomic-embed-text:latest",
                embedding_dims=4,
            )
        )
        try:
            with patch("ollama_agent.rag.manager.logger.warning") as mock_warn:
                await diff_model_mgr.aload_database("meta_db")
            assert diff_model_mgr.model_mismatch_warning is not None
            assert "embeddinggemma-2:740m" in diff_model_mgr.model_mismatch_warning
            assert "nomic-embed-text:latest" in diff_model_mgr.model_mismatch_warning
            mock_warn.assert_called_once()
            await diff_model_mgr.aunload()
            assert diff_model_mgr.model_mismatch_warning is None
            assert diff_model_mgr.collection_metadata == {}
        finally:
            await diff_model_mgr.aclose()

        # Reload with wrong explicit embedding_dims -> raises RAGError and preserves previous active DB
        wrong_dims_mgr = RAGManager(RAGSettings(rag_dir=str(self.rag_dir), embedding_dims=8))
        try:
            await wrong_dims_mgr.acreate_database("ok_8d_db")
            await wrong_dims_mgr.aload_database("ok_8d_db")
            with pytest.raises(RAGError, match="expects 4-dimensional vectors"):
                await wrong_dims_mgr.aload_database("meta_db")
            assert wrong_dims_mgr.current_database == "ok_8d_db"
        finally:
            await wrong_dims_mgr.aclose()

    async def test_legacy_v1_database_upgrades_text_index_in_place(self) -> None:
        """Loading a legacy v1 DB without metadata or text index upgrades it in-place for lexical search."""
        v1_path = self.rag_dir / "legacy_v1"
        v1_path.mkdir()
        raw_client = QdrantClient(path=str(v1_path), force_disable_check_same_thread=True)
        try:
            raw_client.create_collection(
                collection_name=RAGManager.COLLECTION_NAME,
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )
            raw_client.upsert(
                collection_name=RAGManager.COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=generate_point_id("/legacy/doc.txt", 0),
                        vector=[1.0, 0.0, 0.0, 0.0],
                        payload={
                            "content": "legacy_v1_unique_identifier stored before upgrade",
                            "filename": "doc.txt",
                            "source": "/legacy/doc.txt",
                        },
                    )
                ],
            )
        finally:
            raw_client.close()

        await self.manager.aload_database("legacy_v1")
        assert self.manager.collection_metadata == {}
        assert self.manager.model_mismatch_warning is None
        hits = await self.manager.search("legacy_v1_unique_identifier", retrieval_mode="lexical")
        assert len(hits) == 1
        assert hits[0]["content"] == "legacy_v1_unique_identifier stored before upgrade"
        assert hits[0]["filename"] == "doc.txt"
        assert hits[0]["source"] == "/legacy/doc.txt"

    async def test_query_prefix_mismatch_clears_without_force(self) -> None:
        """A query_prefix-only mismatch warning clears via add_file or add_directory without force=True."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp).resolve() / "guide.txt"
            doc.write_text("Prefix mismatch test document.", encoding="utf-8")

            await self.manager.acreate_database("query_prefix_warn_db")
            await self.manager.aload_database("query_prefix_warn_db")
            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                await self.manager.add_file(str(doc))
            await self.manager.aunload()

            # 1. Clears via add_file() without force=True and with zero embed calls
            diff_query_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    embedding_dims=4,
                    chunk_size=100,
                    chunk_overlap=20,
                    query_prefix="search_query: ",
                )
            )
            try:
                with patch("ollama_agent.rag.manager.logger.warning") as mock_warn:
                    await diff_query_mgr.aload_database("query_prefix_warn_db")
                assert diff_query_mgr.model_mismatch_warning is not None
                assert "different embedding prefixes" in diff_query_mgr.model_mismatch_warning
                assert "query_prefix_warn_db" in diff_query_mgr.model_mismatch_warning
                mock_warn.assert_called_once()

                mock_ollama = AsyncMock()
                diff_query_mgr._ollama_client = mock_ollama
                unchanged_res = await diff_query_mgr.add_file(str(doc))
                assert unchanged_res["unchanged"] is True
                mock_ollama.embed.assert_not_awaited()
                assert diff_query_mgr.model_mismatch_warning is None
                assert diff_query_mgr.collection_metadata["query_prefix"] == "search_query: {text}"
            finally:
                await diff_query_mgr.aclose()

            # 2. Clears via add_directory() without force=True and with zero embed calls
            diff_query_dir_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    embedding_dims=4,
                    chunk_size=100,
                    chunk_overlap=20,
                    query_prefix="query: ",
                )
            )
            try:
                await diff_query_dir_mgr.aload_database("query_prefix_warn_db")
                assert diff_query_dir_mgr.model_mismatch_warning is not None
                mock_ollama = AsyncMock()
                diff_query_dir_mgr._ollama_client = mock_ollama
                dir_res = await diff_query_dir_mgr.add_directory(docs_tmp)
                assert dir_res["added"] == 0
                assert dir_res["unchanged"] == 1
                mock_ollama.embed.assert_not_awaited()
                assert diff_query_dir_mgr.model_mismatch_warning is None
                assert diff_query_dir_mgr.collection_metadata["query_prefix"] == "query: {text}"
            finally:
                await diff_query_dir_mgr.aclose()

    async def test_document_prefix_mismatch_and_legacy_v1_silence(self) -> None:
        """Verify document_prefix divergence warns and clears on re-index, while legacy v1 DBs stay silent."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp).resolve() / "guide.txt"
            doc.write_text("Prefix mismatch test document.", encoding="utf-8")

            await self.manager.acreate_database("doc_prefix_warn_db")
            await self.manager.aload_database("doc_prefix_warn_db")
            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                await self.manager.add_file(str(doc))
            await self.manager.aunload()

            diff_doc_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    embedding_dims=4,
                    chunk_size=100,
                    chunk_overlap=20,
                    document_prefix="search_document: ",
                )
            )
            try:
                with patch("ollama_agent.rag.manager.logger.warning") as mock_warn:
                    await diff_doc_mgr.aload_database("doc_prefix_warn_db")
                assert diff_doc_mgr.model_mismatch_warning is not None
                assert "different embedding prefixes" in diff_doc_mgr.model_mismatch_warning
                mock_warn.assert_called_once()

                with patch.object(
                    RAGManager,
                    "_embed_texts",
                    AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts)),
                ):
                    res = await diff_doc_mgr.add_file(str(doc))
                assert res["unchanged"] is False
                assert diff_doc_mgr.model_mismatch_warning is None
                assert diff_doc_mgr.collection_metadata["document_prefix"] == "search_document: {text}"
            finally:
                await diff_doc_mgr.aclose()

        # Legacy v1 DB without metadata never triggers a prefix mismatch warning even with custom prefixes.
        v1_path = self.rag_dir / "legacy_v1_prefix"
        v1_path.mkdir()
        raw_client = QdrantClient(path=str(v1_path), force_disable_check_same_thread=True)
        try:
            raw_client.create_collection(
                collection_name=RAGManager.COLLECTION_NAME,
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )
        finally:
            raw_client.close()

        custom_mgr = RAGManager(
            RAGSettings(
                rag_dir=str(self.rag_dir),
                embedding_dims=4,
                query_prefix="query: ",
                document_prefix="passage: ",
            )
        )
        try:
            await custom_mgr.aload_database("legacy_v1_prefix")
            assert custom_mgr.model_mismatch_warning is None
        finally:
            await custom_mgr.aclose()

    async def test_asymmetric_prefixes_sent_to_ollama_while_stored_content_stays_unprefixed(self) -> None:
        """Verify explicit prefixes reach Ollama while Qdrant stays unprefixed, and default sends raw text."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            md_file = Path(docs_tmp) / "guide.md"
            md_file.write_text("# Auth\nUse short-lived JWT bearer tokens.", encoding="utf-8")
            txt_file = Path(docs_tmp) / "notes.txt"
            txt_file.write_text("Plain deployment checklist.", encoding="utf-8")

            # 1. Explicit asymmetric prefixes configured via RAGSettings
            prefixed_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    chunk_size=100,
                    chunk_overlap=20,
                    embedding_dims=4,
                    query_prefix="task: search result | query: {text}",
                    document_prefix="title: {title} | text: {text}",
                )
            )
            recorded_inputs: list[list[str]] = []

            async def fake_embed(
                *,
                model: str,
                input: list[str],  # noqa: A002
                dimensions: int | None = None,
            ) -> MagicMock:
                assert model == "embeddinggemma-2:740m"
                assert dimensions == 4
                recorded_inputs.append(list(input))
                return MagicMock(embeddings=[[1.0, 0.0, 0.0, 0.0]] * len(input))

            try:
                await prefixed_mgr.acreate_database("prefix_db")
                await prefixed_mgr.aload_database("prefix_db")
                mock_ollama = AsyncMock()
                mock_ollama.embed.side_effect = fake_embed
                prefixed_mgr._ollama_client = mock_ollama

                await prefixed_mgr.add_file(str(md_file))
                await prefixed_mgr.add_file(str(txt_file))
                hits = await prefixed_mgr.search("JWT bearer tokens", top_k=2, retrieval_mode="dense")

                assert recorded_inputs == [
                    ["title: guide.md (Auth) | text: # Auth\nUse short-lived JWT bearer tokens."],
                    ["title: notes.txt | text: Plain deployment checklist."],
                    ["task: search result | query: JWT bearer tokens"],
                ]
                by_file = {hit["filename"]: hit for hit in hits}
                assert by_file["guide.md"]["content"] == "# Auth\nUse short-lived JWT bearer tokens."
                assert by_file["guide.md"]["section"] == "Auth"
                assert by_file["notes.txt"]["content"] == "Plain deployment checklist."
                assert "title:" not in by_file["guide.md"]["content"]
            finally:
                await prefixed_mgr.aclose()

            # 2. Default (empty prefixes) sends raw text without any model-family preset
            recorded_inputs.clear()
            await self.manager.acreate_database("raw_prefix_db")
            await self.manager.aload_database("raw_prefix_db")
            raw_ollama = AsyncMock()
            raw_ollama.embed.side_effect = fake_embed
            self.manager._ollama_client = raw_ollama

            await self.manager.add_file(str(md_file))
            await self.manager.search("JWT bearer tokens", top_k=2, retrieval_mode="dense")

            assert recorded_inputs == [
                ["# Auth\nUse short-lived JWT bearer tokens."],
                ["JWT bearer tokens"],
            ]

    async def test_hybrid_dense_mmr_and_lexical_retrieval_modes(self) -> None:
        """Real QdrantLocal tests for hybrid BM25+dense fusion, dense MMR diversity, and zero-Ollama lexical search."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp)
            code_file = docs_dir / "parser.py"
            near_a = docs_dir / "near_a.md"
            near_b = docs_dir / "near_b.md"
            diverse = docs_dir / "diverse.md"

            code_file.write_text("def x_k9_parse_jwt_header(raw: str) -> dict:\n    return {}\n", encoding="utf-8")
            near_a.write_text("Primary vector cluster note alpha.", encoding="utf-8")
            near_b.write_text("Near duplicate vector cluster note beta.", encoding="utf-8")
            diverse.write_text("Orthogonal architecture overview gamma.", encoding="utf-8")

            await self.manager.acreate_database("modes_db")
            await self.manager.aload_database("modes_db")

            def vector_for(text: str) -> list[float]:
                if "def x_k9_parse_jwt_header" in text:
                    return [0.0, 0.0, 1.0, 0.0]  # orthogonal to query vector [1, 0, 0, 0]!
                if "Primary vector cluster" in text:
                    return [1.0, 0.0, 0.0, 0.0]
                if "Near duplicate vector cluster" in text:
                    return [0.99, 0.14, 0.0, 0.0]
                if "Orthogonal architecture" in text:
                    return [0.7, 0.7, 0.0, 0.0]
                return [1.0, 0.0, 0.0, 0.0]

            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = lambda **kw: MagicMock(embeddings=[vector_for(t) for t in kw["input"]])
            self.manager._ollama_client = mock_ollama

            await self.manager.add_directory(str(docs_dir))

            # 1. With score_threshold=0.5, dense-only misses orthogonal parser.py, while hybrid surfaces it via BM25!
            self.settings.score_threshold = 0.5
            dense_only_hits = await self.manager.search("x_k9_parse_jwt_header", top_k=4, retrieval_mode="dense")
            assert all(hit["filename"] != "parser.py" for hit in dense_only_hits)
            hybrid_hits = await self.manager.search("x_k9_parse_jwt_header", top_k=4, retrieval_mode="hybrid")
            assert any(hit["filename"] == "parser.py" for hit in hybrid_hits)
            self.settings.score_threshold = None

            # 2. Dense mode without MMR puts near-duplicate near_b.md #2; with MMR it promotes diverse.md ahead of it.
            plain_dense = await self.manager.search(
                "cluster overview", top_k=3, extensions=[".md"], retrieval_mode="dense"
            )
            assert [hit["filename"] for hit in plain_dense] == ["near_a.md", "near_b.md", "diverse.md"]
            self.settings.mmr_diversity = 0.8
            mmr_hits = await self.manager.search(
                "cluster overview", top_k=3, extensions=[".md"], retrieval_mode="dense"
            )
            assert [hit["filename"] for hit in mmr_hits] == ["near_a.md", "diverse.md", "near_b.md"]
            self.settings.mmr_diversity = None

            # 3. Lexical mode finds exact identifier with ZERO Ollama embed calls
            mock_ollama.embed.reset_mock()
            lexical_hits = await self.manager.search("x_k9_parse_jwt_header", top_k=4, retrieval_mode="lexical")
            assert len(lexical_hits) == 1
            assert lexical_hits[0]["filename"] == "parser.py"
            mock_ollama.embed.assert_not_awaited()

    async def test_search_filters_filename_extensions_and_path_prefix(self) -> None:
        """Real QdrantLocal tests for filename, extensions, and path_prefix filtering."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp).resolve()
            sub_a = docs_dir / "sub_a"
            sub_b = docs_dir / "sub_b"
            sub_a.mkdir()
            sub_b.mkdir()

            (sub_a / "auth.py").write_text("def verify_token(): return 'sub_a_token'", encoding="utf-8")
            (sub_a / "readme.md").write_text("# Auth\nverify_token documentation in sub_a", encoding="utf-8")
            (sub_b / "auth.py").write_text("def verify_token(): return 'sub_b_token'", encoding="utf-8")
            (sub_b / "config.json").write_text('{"verify_token": true}', encoding="utf-8")

            await self.manager.acreate_database("filter_db")
            await self.manager.aload_database("filter_db")

            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                await self.manager.add_directory(str(docs_dir))

                by_filename = await self.manager.search("verify_token", top_k=10, filename="auth.py")
                assert len(by_filename) == 2
                assert all(h["filename"] == "auth.py" for h in by_filename)

                by_ext = await self.manager.search("verify_token", top_k=10, extensions=["MD", ".json"])
                assert {h["filename"] for h in by_ext} == {"readme.md", "config.json"}

                by_prefix = await self.manager.search("verify_token", top_k=10, path_prefix=f"{sub_a}/")
                assert {h["filename"] for h in by_prefix} == {"auth.py", "readme.md"}
                assert all(h["source"].startswith(str(sub_a)) for h in by_prefix)

                combined = await self.manager.search(
                    "verify_token",
                    top_k=10,
                    extensions=["py"],
                    path_prefix=f"{sub_a}/",
                )
                assert len(combined) == 1
                assert combined[0]["source"] == str(sub_a / "auth.py")

    async def test_post_rrf_max_chunks_per_source_diversity_cap(self) -> None:
        """Ensure a single large file cannot crowd out other matching sources past max_chunks_per_source."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp)
            big = docs_dir / "big.txt"
            other = docs_dir / "other.txt"
            big.write_text(
                "\n".join(f"shared_topic paragraph line {i} " + ("word " * 10) for i in range(12)), encoding="utf-8"
            )
            other.write_text("shared_topic concise summary in other document.", encoding="utf-8")

            self.settings.max_chunks_per_source = 2
            await self.manager.acreate_database("diversity_db")
            await self.manager.aload_database("diversity_db")

            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                big_res = await self.manager.add_file(str(big))
                assert big_res["chunks"] >= 5
                await self.manager.add_file(str(other))

                hits = await self.manager.search("shared_topic", top_k=5)
                big_hits = [h for h in hits if h["filename"] == "big.txt"]
                other_hits = [h for h in hits if h["filename"] == "other.txt"]
                assert len(big_hits) == 2
                assert len(other_hits) == 1

    async def test_neighbor_expansion_flag_and_setting_single_retrieve(self) -> None:
        """Neighbor expansion fetches neighbors in one retrieve() call and updates content and line spans."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp) / "chapter.txt"
            doc.write_text(
                "Line 1 alpha_chunk_zero_marker text.\n"
                "Line 2 beta_chunk_one_marker text.\n"
                "Line 3 gamma_chunk_two_marker text.\n"
                "Line 4 delta_chunk_three_marker text.\n",
                encoding="utf-8",
            )
            mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    chunk_size=42,
                    chunk_overlap=0,
                    embedding_dims=4,
                    neighbor_window=0,
                )
            )
            try:
                await mgr.acreate_database("neighbor_db")
                await mgr.aload_database("neighbor_db")

                with patch.object(
                    RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
                ):
                    added = await mgr.add_file(str(doc))
                    assert added["chunks"] == 4

                assert mgr._client is not None
                with patch.object(mgr._client, "retrieve", wraps=mgr._client.retrieve) as spy_retrieve:
                    # Without expansion: only chunk 1 returned, retrieve not called.
                    plain_hits = await mgr.search("beta_chunk_one_marker", top_k=1, retrieval_mode="lexical")
                    assert len(plain_hits) == 1
                    assert "beta_chunk_one_marker" in plain_hits[0]["content"]
                    assert "alpha_chunk_zero_marker" not in plain_hits[0]["content"]
                    assert "expanded" not in plain_hits[0]
                    assert (plain_hits[0]["start_line"], plain_hits[0]["end_line"]) == (2, 2)
                    spy_retrieve.assert_not_called()

                    # With expand_neighbors=True: merges chunks 0, 1, 2 in order via ONE retrieve call.
                    expanded_hits = await mgr.search(
                        "beta_chunk_one_marker",
                        top_k=1,
                        retrieval_mode="lexical",
                        expand_neighbors=True,
                    )
                    assert len(expanded_hits) == 1
                    spy_retrieve.assert_called_once()
                    merged = expanded_hits[0]
                    assert merged["expanded"] is True
                    assert (merged["start_line"], merged["end_line"]) == (1, 3)
                    pos0 = merged["content"].index("alpha_chunk_zero_marker")
                    pos1 = merged["content"].index("beta_chunk_one_marker")
                    pos2 = merged["content"].index("gamma_chunk_two_marker")
                    assert pos0 < pos1 < pos2

                    # With settings.neighbor_window=1 and expand_neighbors=False: expands automatically.
                    spy_retrieve.reset_mock()
                    mgr.settings.neighbor_window = 1
                    auto_expanded = await mgr.search("gamma_chunk_two_marker", top_k=1, retrieval_mode="lexical")
                    spy_retrieve.assert_called_once()
                    assert auto_expanded[0]["expanded"] is True
                    assert (auto_expanded[0]["start_line"], auto_expanded[0]["end_line"]) == (2, 4)
            finally:
                await mgr.aclose()

    async def test_incremental_hashing_force_and_chunk_config_changes(self) -> None:
        """Real QdrantLocal tests for incremental file_hash skipping, force=True, and chunk config changes."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc_a = Path(docs_tmp).resolve() / "a.txt"
            doc_b = Path(docs_tmp).resolve() / "b.txt"
            doc_a.write_text("Initial document A.", encoding="utf-8")
            doc_b.write_text("Initial document B.", encoding="utf-8")

            await self.manager.acreate_database("hash_db")
            await self.manager.aload_database("hash_db")

            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = lambda **kw: MagicMock(embeddings=[[1.0, 0.0, 0.0, 0.0]] * len(kw["input"]))
            self.manager._ollama_client = mock_ollama

            assert await self.manager.add_file(str(doc_a)) == {"file": str(doc_a), "chunks": 1, "unchanged": False}
            assert mock_ollama.embed.await_count == 1

            # Unchanged file skips Ollama completely
            assert await self.manager.add_file(str(doc_a)) == {"file": str(doc_a), "chunks": 1, "unchanged": True}
            assert mock_ollama.embed.await_count == 1

            # force=True bypasses hash check
            assert await self.manager.add_file(str(doc_a), force=True) == {
                "file": str(doc_a),
                "chunks": 1,
                "unchanged": False,
            }
            assert mock_ollama.embed.await_count == 2

            # Modified content triggers re-indexing
            doc_a.write_text("Updated document A content.", encoding="utf-8")
            assert await self.manager.add_file(str(doc_a)) == {"file": str(doc_a), "chunks": 1, "unchanged": False}
            assert mock_ollama.embed.await_count == 3

            # Changed chunk_size vs collection metadata prevents skipping unchanged files
            await self.manager.add_file(str(doc_b))
            assert mock_ollama.embed.await_count == 4
            self.settings.chunk_size = 50
            assert await self.manager.add_file(str(doc_b)) == {"file": str(doc_b), "chunks": 1, "unchanged": False}
            assert mock_ollama.embed.await_count == 5

    async def test_multi_file_batching_and_directory_pruning(self) -> None:
        """Real QdrantLocal tests for multi-file batch embedding and safe directory pruning."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            root = Path(docs_tmp).resolve()
            proj_dir = root / "proj"
            other_dir = root / "other"
            proj_dir.mkdir()
            other_dir.mkdir()

            files = [proj_dir / f"file_{i}.txt" for i in range(6)]
            for idx, fpath in enumerate(files):
                fpath.write_text(f"Document content number {idx}.", encoding="utf-8")
            external_file = other_dir / "keep_me.txt"
            external_file.write_text("External file outside proj directory.", encoding="utf-8")

            await self.manager.acreate_database("batch_db")
            await self.manager.aload_database("batch_db")

            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = lambda **kw: MagicMock(embeddings=[[1.0, 0.0, 0.0, 0.0]] * len(kw["input"]))
            self.manager._ollama_client = mock_ollama

            # 1. All 6 small files embedded in ONE Ollama embed() call
            first_dir = await self.manager.add_directory(str(proj_dir))
            assert first_dir == {
                "added": 6,
                "unchanged": 0,
                "failed": 0,
                "skipped": 0,
                "pruned": 0,
                "truncated": False,
            }
            assert mock_ollama.embed.await_count == 1
            assert len(mock_ollama.embed.call_args.kwargs["input"]) == 6

            # 2. Re-running skips all 6 unchanged files with ZERO Ollama calls
            mock_ollama.embed.reset_mock()
            second_dir = await self.manager.add_directory(str(proj_dir))
            assert second_dir == {
                "added": 0,
                "unchanged": 6,
                "failed": 0,
                "skipped": 0,
                "pruned": 0,
                "truncated": False,
            }
            mock_ollama.embed.assert_not_awaited()

            # 3. Pruning removes deleted files under proj_dir while leaving external files intact
            await self.manager.add_file(str(external_file))
            files[4].unlink()
            files[5].unlink()

            pruned_res = await self.manager.add_directory(str(proj_dir), prune=True)
            assert pruned_res == {
                "added": 0,
                "unchanged": 4,
                "failed": 0,
                "skipped": 0,
                "pruned": 2,
                "truncated": False,
            }
            remaining_sources = {s["source"] for s in await self.manager.alist_sources()}
            assert str(files[4]) not in remaining_sources
            assert str(files[5]) not in remaining_sources
            assert str(external_file) in remaining_sources
            assert len(remaining_sources) == 5

            # 4. Truncated directory scan MUST NOT prune even when prune=True
            files[3].unlink()
            with patch("ollama_agent.rag.manager.MAX_INDEXED_FILES", 2):
                trunc_res = await self.manager.add_directory(str(proj_dir), prune=True)
            assert trunc_res["truncated"] is True
            assert trunc_res["pruned"] == 0
            assert str(files[3]) in {s["source"] for s in await self.manager.alist_sources()}

    async def test_list_sources_remove_source_and_cached_corpus_manifest(self) -> None:
        """Real QdrantLocal tests for list_sources, remove_source, and manifest caching/invalidation."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp).resolve()
            f_a = docs_dir / "a.txt"
            f_b = docs_dir / "b.txt"
            f_c = docs_dir / "c.txt"
            f_a.write_text(" ".join(f"alpha{i}" for i in range(25)), encoding="utf-8")
            f_b.write_text("beta single chunk", encoding="utf-8")
            f_c.write_text("gamma single chunk", encoding="utf-8")

            await self.manager.acreate_database("manifest_db")
            await self.manager.aload_database("manifest_db")

            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                add_a = await self.manager.add_file(str(f_a))
                await self.manager.add_file(str(f_b))
                await self.manager.add_file(str(f_c))

                sources = await self.manager.alist_sources()
                assert sources == [
                    {"source": str(f_a), "filename": "a.txt", "chunks": add_a["chunks"]},
                    {"source": str(f_b), "filename": "b.txt", "chunks": 1},
                    {"source": str(f_c), "filename": "c.txt", "chunks": 1},
                ]

                assert self.manager._client is not None
                with patch.object(self.manager._client, "scroll", wraps=self.manager._client.scroll) as spy_scroll:
                    manifest_trunc = await self.manager.aget_corpus_manifest(max_entries=2)
                    assert manifest_trunc == {
                        "database": "manifest_db",
                        "total_chunks": add_a["chunks"] + 2,
                        "total_files": 3,
                        "sources": [str(f_a), str(f_b)],
                        "truncated": True,
                    }
                    first_scrolls = spy_scroll.call_count
                    assert first_scrolls >= 1

                    # Subsequent call hits cache without scrolling Qdrant again
                    manifest_full = await self.manager.aget_corpus_manifest(max_entries=10)
                    assert spy_scroll.call_count == first_scrolls
                    assert manifest_full["truncated"] is False
                    assert manifest_full["sources"] == [str(f_a), str(f_b), str(f_c)]

                # Removing a source deletes all its chunks and invalidates manifest cache
                removed_count = await self.manager.aremove_source(str(f_a))
                assert removed_count == add_a["chunks"]

                manifest_after_remove = await self.manager.aget_corpus_manifest()
                assert manifest_after_remove["total_files"] == 2
                assert manifest_after_remove["total_chunks"] == 2
                assert manifest_after_remove["sources"] == [str(f_b), str(f_c)]

                # Removing with an unnormalized path resolves to the stored canonical source path
                unnormalized = str(docs_dir / "." / "b.txt")
                assert await self.manager.aremove_source(unnormalized) == 1
                assert len(await self.manager.alist_sources()) == 1

                # Removing a missing source raises RAGError
                with pytest.raises(RAGError, match="Source not found"):
                    await self.manager.aremove_source(str(docs_dir / "missing.txt"))

                # Adding a file invalidates manifest cache
                await self.manager.add_file(str(f_b))
                assert self.manager._manifest_cache is None
                refreshed = await self.manager.aget_corpus_manifest()
                assert refreshed["total_files"] == 2

    async def test_real_pdf_indexing_and_search_preserves_page_metadata(self) -> None:
        """End-to-end real PDF loading, indexing, and search preserving 1-based page metadata."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            pdf_path = Path(docs_tmp) / "handbook.pdf"
            pdf_path.write_bytes(
                _build_pdf_bytes(
                    [
                        "Page one covers installation steps and environment variables.",
                        "Page two explains quantum_flux_calibration diagnostics in detail.",
                    ]
                )
            )

            await self.manager.acreate_database("pdf_db")
            await self.manager.aload_database("pdf_db")

            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                add_res = await self.manager.add_file(str(pdf_path))
                assert add_res["chunks"] == 2
                assert add_res["unchanged"] is False

                hits = await self.manager.search("quantum_flux_calibration", top_k=2, retrieval_mode="hybrid")
                assert hits
                top = hits[0]
                assert top["filename"] == "handbook.pdf"
                assert top["ext"] == ".pdf"
                assert top["page"] == 2
                assert "quantum_flux_calibration" in top["content"]

                lex_hits = await self.manager.search("installation", top_k=2, retrieval_mode="lexical")
                assert len(lex_hits) == 1
                assert lex_hits[0]["page"] == 1

    async def test_index_sig_reindexes_on_model_prefix_overlap_and_metadata_refresh(self) -> None:
        """Per-point index_sig re-indexes on model/prefix/chunk changes and refreshes metadata only when uniform."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp).resolve()
            f_a = docs_dir / "a.txt"
            f_b = docs_dir / "b.txt"
            f_a.write_text("Alpha document text.", encoding="utf-8")
            f_b.write_text("Beta document text.", encoding="utf-8")

            await self.manager.acreate_database("sig_db")
            await self.manager.aload_database("sig_db")
            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                await self.manager.add_directory(str(docs_dir))
                # add_directory(..., force=True) re-indexes even when files are unchanged
                forced = await self.manager.add_directory(str(docs_dir), force=True)
                assert forced["added"] == 2
                assert forced["unchanged"] == 0
            await self.manager.aunload()

            # Reload with different embedder_model -> mismatch warning set; single file re-index must NOT clear it!
            new_model_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    embedder_model="nomic-embed-text:latest",
                    embedding_dims=4,
                    chunk_size=100,
                    chunk_overlap=20,
                )
            )
            try:
                await new_model_mgr.aload_database("sig_db")
                assert new_model_mgr.model_mismatch_warning is not None
                with patch.object(
                    RAGManager,
                    "_embed_texts",
                    AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts)),
                ):
                    res_a = await new_model_mgr.add_file(str(f_a))
                    assert res_a["unchanged"] is False
                    # b.txt still carries the old model's index_sig -> warning and old metadata must stay intact.
                    assert new_model_mgr.model_mismatch_warning is not None
                    assert new_model_mgr.collection_metadata["embedder_model"] == "embeddinggemma-2:740m"

                    # Re-indexing the directory updates b.txt (skipping already-updated a.txt) and refreshes metadata.
                    dir_res = await new_model_mgr.add_directory(str(docs_dir))
                    assert dir_res["unchanged"] == 1
                    assert dir_res["added"] == 1
                    assert new_model_mgr.model_mismatch_warning is None
                    assert new_model_mgr.collection_metadata["embedder_model"] == "nomic-embed-text:latest"
            finally:
                await new_model_mgr.aclose()

            # Changing document_prefix alone changes index_sig and triggers re-indexing.
            prefix_mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    embedder_model="nomic-embed-text:latest",
                    document_prefix="custom_doc: {text}",
                    embedding_dims=4,
                    chunk_size=100,
                    chunk_overlap=20,
                )
            )
            try:
                await prefix_mgr.aload_database("sig_db")
                with patch.object(
                    RAGManager,
                    "_embed_texts",
                    AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts)),
                ):
                    res_pref = await prefix_mgr.add_file(str(f_a))
                    assert res_pref["unchanged"] is False
            finally:
                await prefix_mgr.aclose()

    async def test_partial_delete_failure_self_heals_on_next_add_file_and_directory(self) -> None:
        """Orphaned trailing chunks after a delete failure invalidate source state and self-heal on retry."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp).resolve()
            doc_a = docs_dir / "heal_a.txt"
            doc_b = docs_dir / "heal_b.txt"
            long_text = " ".join(f"TokenWord{i:03d}" for i in range(40))
            doc_a.write_text(long_text, encoding="utf-8")
            doc_b.write_text(long_text, encoding="utf-8")

            await self.manager.acreate_database("heal_db")
            await self.manager.aload_database("heal_db")

            with patch.object(
                RAGManager, "_embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0, 0.0, 0.0]] * len(texts))
            ):
                init_a = await self.manager.add_file(str(doc_a))
                init_b = await self.manager.add_file(str(doc_b))
                assert init_a["chunks"] > 1
                assert init_b["chunks"] > 1

                # Prime manifest cache before a partial failure: upsert succeeds, delete fails!
                assert await self.manager.aget_active_corpus_manifest() is not None
                assert self.manager._manifest_cache is not None

                doc_a.write_text("Short updated A.", encoding="utf-8")
                doc_b.write_text("Short updated B.", encoding="utf-8")
                with (
                    patch.object(RAGManager, "_delete_source_points", AsyncMock(side_effect=RAGError("delete failed"))),
                    pytest.raises(RAGError, match="delete failed"),
                ):
                    await self.manager.add_file(str(doc_a))
                # Manifest cache was invalidated immediately under lock after upsert, despite delete failure.
                assert self.manager._manifest_cache is None

                with (
                    patch.object(RAGManager, "_delete_source_points", AsyncMock(side_effect=RAGError("delete failed"))),
                    pytest.raises(RAGError, match="delete failed"),
                ):
                    await self.manager.add_file(str(doc_b))

                # Retry add_file on doc_a -> detects mixed hashes / chunk count mismatch and repairs orphans!
                healed_a = await self.manager.add_file(str(doc_a))
                assert healed_a == {"file": str(doc_a), "chunks": 1, "unchanged": False}
                assert await self.manager.add_file(str(doc_a)) == {"file": str(doc_a), "chunks": 1, "unchanged": True}

                # Retry add_directory -> skips healed doc_a and automatically repairs doc_b!
                dir_res = await self.manager.add_directory(str(docs_dir))
                assert dir_res["unchanged"] == 1
                assert dir_res["added"] == 1
                sources = {entry["source"]: entry["chunks"] for entry in await self.manager.alist_sources()}
                assert sources == {str(doc_a): 1, str(doc_b): 1}

    async def test_active_corpus_manifest_returns_none_when_unloaded_and_guards_client_swap(self) -> None:
        """Atomic manifest returns None when unloaded and mid-operation unload raises RAGError."""
        assert self.manager.get_active_corpus_manifest() is None
        assert await self.manager.aget_active_corpus_manifest() is None

        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp).resolve() / "note.txt"
            doc.write_text("Concurrency check document.", encoding="utf-8")

            await self.manager.acreate_database("atomic_manifest_db")
            await self.manager.aload_database("atomic_manifest_db")
            manifest = await self.manager.aget_active_corpus_manifest()
            assert manifest == {
                "database": "atomic_manifest_db",
                "total_chunks": 0,
                "total_files": 0,
                "sources": [],
                "truncated": False,
            }

            async def embed_and_unload(texts: list[str]) -> list[list[float]]:
                self.manager.unload()
                return [[1.0, 0.0, 0.0, 0.0]] * len(texts)

            with (
                patch.object(RAGManager, "_embed_texts", side_effect=embed_and_unload),
                pytest.raises(RAGError, match="Active RAG database changed"),
            ):
                await self.manager.add_file(str(doc))

            assert await self.manager.aget_active_corpus_manifest() is None

    async def test_path_prefix_segment_boundary_pushdown_and_legacy_v1_fallback(self) -> None:
        """path_prefix enforces segment boundaries, pushes down on v2 (no starvation), and works on legacy v1."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            root = Path(docs_tmp).resolve()
            src_dir = root / "src"
            src2_dir = root / "src2"
            src_dir.mkdir()
            src2_dir.mkdir()

            # Target in src/ plus 60 higher-scoring distractors in src2/ to prove zero starvation with v2 pushdown.
            (src_dir / "target.py").write_text("shared_keyword target_in_src", encoding="utf-8")
            for idx in range(60):
                (src2_dir / f"distractor_{idx:02d}.py").write_text(
                    f"shared_keyword distractor_{idx:02d} in src2", encoding="utf-8"
                )

            await self.manager.acreate_database("prefix_boundary_db")
            await self.manager.aload_database("prefix_boundary_db")

            async def fake_embed(texts: list[str]) -> list[list[float]]:
                return [[0.5, 0.86, 0.0, 0.0] if "target_in_src" in text else [1.0, 0.0, 0.0, 0.0] for text in texts]

            with patch.object(RAGManager, "_embed_texts", side_effect=fake_embed):
                await self.manager.add_directory(str(root))

                # Without trailing slash, "src" must NOT match sibling "src2", and v2 pushdown avoids starvation!
                hits = await self.manager.search("shared_keyword", top_k=5, path_prefix=str(src_dir))
                assert len(hits) == 1
                assert hits[0]["source"] == str(src_dir / "target.py")

                # Root "/" prefix matches everything.
                root_hits = await self.manager.search("shared_keyword", top_k=3, path_prefix="/")
                assert len(root_hits) == 3

                # Backslash separators normalize to POSIX slashes and still match via pushdown.
                win_style_prefix = str(src_dir).replace("/", "\\") + "\\"
                win_hits = await self.manager.search("shared_keyword", top_k=5, path_prefix=win_style_prefix)
                assert [h["source"] for h in win_hits] == [str(src_dir / "target.py")]

                # Leading "~" expands against the user's home directory.
                with patch.object(Path, "expanduser", return_value=src_dir):
                    tilde_hits = await self.manager.search("shared_keyword", top_k=5, path_prefix="~/src")
                assert [h["source"] for h in tilde_hits] == [str(src_dir / "target.py")]

        # Legacy v1 collection without source_prefixes still isolates sibling directories via post-filter.
        v1_path = self.rag_dir / "legacy_prefix_v1"
        v1_path.mkdir()
        raw_client = QdrantClient(path=str(v1_path), force_disable_check_same_thread=True)
        try:
            raw_client.create_collection(
                collection_name=RAGManager.COLLECTION_NAME,
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )
            raw_client.upsert(
                collection_name=RAGManager.COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=generate_point_id("/repo/src/a.py", 0),
                        vector=[1.0, 0.0, 0.0, 0.0],
                        payload={"content": "legacy_token a", "filename": "a.py", "source": "/repo/src/a.py"},
                    ),
                    PointStruct(
                        id=generate_point_id("/repo/src2/b.py", 0),
                        vector=[1.0, 0.0, 0.0, 0.0],
                        payload={"content": "legacy_token b", "filename": "b.py", "source": "/repo/src2/b.py"},
                    ),
                ],
            )
        finally:
            raw_client.close()

        await self.manager.aload_database("legacy_prefix_v1")
        v1_hits = await self.manager.search("legacy_token", top_k=5, path_prefix="/repo/src", retrieval_mode="lexical")
        assert [h["source"] for h in v1_hits] == ["/repo/src/a.py"]

    async def test_hybrid_mmr_diversity_and_candidates_limit_clamp(self) -> None:
        """mmr_diversity applies in hybrid dense prefetch and clamps candidates_limit to 16_384."""
        self.settings.mmr_diversity = 0.7
        clamped = self.manager._build_dense_query([1.0, 0.0, 0.0, 0.0], fetch_k=50_000)
        assert isinstance(clamped, NearestQuery)
        assert clamped.mmr is not None
        assert clamped.mmr.candidates_limit == 16_384

        with tempfile.TemporaryDirectory() as docs_tmp:
            docs_dir = Path(docs_tmp)
            (docs_dir / "near_a.md").write_text("Shared topic cluster note alpha.", encoding="utf-8")
            (docs_dir / "near_b.md").write_text("Shared topic cluster note beta.", encoding="utf-8")
            (docs_dir / "diverse.md").write_text("Shared topic cluster note gamma.", encoding="utf-8")

            await self.manager.acreate_database("hybrid_mmr_db")
            await self.manager.aload_database("hybrid_mmr_db")

            def vec_for(text: str) -> list[float]:
                if "alpha" in text:
                    return [1.0, 0.0, 0.0, 0.0]
                if "beta" in text:
                    return [0.99, 0.14, 0.0, 0.0]
                if "gamma" in text:
                    return [0.7, 0.7, 0.0, 0.0]
                return [1.0, 0.0, 0.0, 0.0]

            with patch.object(RAGManager, "_embed_texts", AsyncMock(side_effect=lambda ts: [vec_for(t) for t in ts])):
                await self.manager.add_directory(str(docs_dir))
                assert self.manager._client is not None
                with patch.object(self.manager._client, "query_points", wraps=self.manager._client.query_points) as spy:
                    hits = await self.manager.search("Shared topic cluster", top_k=3, retrieval_mode="hybrid")
                assert len(hits) == 3
                prefetch = spy.call_args.kwargs["prefetch"]
                assert isinstance(prefetch[0].query, NearestQuery)
                assert prefetch[0].query.mmr is not None
                assert prefetch[0].query.mmr.diversity == 0.7

    async def test_directory_cap_counts_failures_and_preflushes_batches(self) -> None:
        """MAX_INDEXED_FILES counts failed files and pre-flushes before exceeding _EMBEDDING_BATCH_SIZE."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            fail_dir = Path(docs_tmp) / "corrupt_cap"
            fail_dir.mkdir()
            for idx in range(4):
                (fail_dir / f"bad_{idx}.txt").write_bytes(b"\x80\x81\x82")

            self.manager._client = _mock_qdrant_client()
            self.manager._current_db = "cap_fail_db"
            with patch("ollama_agent.rag.manager.MAX_INDEXED_FILES", 2):
                cap_res = await self.manager.add_directory(str(fail_dir))
            assert cap_res == {
                "added": 0,
                "unchanged": 0,
                "failed": 2,
                "skipped": 2,
                "pruned": 0,
                "truncated": True,
            }

            preflush_dir = Path(docs_tmp).resolve() / "preflush"
            preflush_dir.mkdir()
            two_chunk_text = f"{'alpha ' * 12}\n\n{'beta ' * 12}"
            (preflush_dir / "f1.txt").write_text(two_chunk_text, encoding="utf-8")
            (preflush_dir / "f2.txt").write_text(two_chunk_text, encoding="utf-8")
            batch_sizes: list[int] = []

            async def record_embed(
                *,
                model: str,
                input: list[str],  # noqa: A002
                dimensions: int | None = None,
            ) -> MagicMock:
                _ = (model, dimensions)
                batch_sizes.append(len(input))
                return MagicMock(embeddings=[[1.0, 0.0, 0.0, 0.0]] * len(input))

            self.manager._client = None
            await self.manager.acreate_database("preflush_db")
            await self.manager.aload_database("preflush_db")
            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = record_embed
            self.manager._ollama_client = mock_ollama

            with patch("ollama_agent.rag.manager._EMBEDDING_BATCH_SIZE", 3):
                pf_res = await self.manager.add_directory(str(preflush_dir))
            assert pf_res["added"] == 2
            assert batch_sizes == [2, 2]

    async def test_batch_poisoning_isolation_and_transport_error_short_circuit(self) -> None:
        """Non-transport batch failures retry per file; transport failures short-circuit without per-file retries."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            batch_dir = Path(docs_tmp).resolve() / "batch_iso"
            batch_dir.mkdir()
            (batch_dir / "a_good.txt").write_text("Healthy file alpha.", encoding="utf-8")
            (batch_dir / "b_poison.txt").write_text("POISON_TOKEN triggers model error.", encoding="utf-8")
            (batch_dir / "c_good.txt").write_text("Healthy file gamma.", encoding="utf-8")

            await self.manager.acreate_database("iso_db")
            await self.manager.aload_database("iso_db")

            async def poison_embed(
                *,
                model: str,
                input: list[str],  # noqa: A002
                dimensions: int | None = None,
            ) -> MagicMock:
                _ = (model, dimensions)
                if any("POISON_TOKEN" in item for item in input):
                    raise ollama.ResponseError("input length exceeds context length")
                return MagicMock(embeddings=[[1.0, 0.0, 0.0, 0.0]] * len(input))

            mock_ollama = AsyncMock()
            mock_ollama.embed.side_effect = poison_embed
            self.manager._ollama_client = mock_ollama

            iso_res = await self.manager.add_directory(str(batch_dir))
            assert iso_res["added"] == 2
            assert iso_res["failed"] == 1
            assert mock_ollama.embed.await_count == 4  # 1 batch attempt + 3 individual retries
            indexed_names = {entry["filename"] for entry in await self.manager.alist_sources()}
            assert indexed_names == {"a_good.txt", "c_good.txt"}

            # Transport error must NOT retry each file individually.
            mock_ollama.embed.reset_mock()
            mock_ollama.embed.side_effect = httpx.ConnectError("refused")
            down_res = await self.manager.add_directory(str(batch_dir), force=True)
            assert down_res["failed"] == 3
            assert down_res["added"] == 0
            assert mock_ollama.embed.await_count == 1

            # Collection/model dimension mismatch must NOT retry each file individually either.
            mock_ollama.embed.reset_mock()
            mock_ollama.embed.side_effect = lambda **kw: MagicMock(embeddings=[[0.1] * 8] * len(kw["input"]))
            dim_res = await self.manager.add_directory(str(batch_dir), force=True)
            assert dim_res["failed"] == 3
            assert dim_res["added"] == 0
            assert mock_ollama.embed.await_count == 1

    async def test_auto_dims_mismatch_detected_on_embed_and_acreate_checks_duplicate_first(self) -> None:
        """embedding_dims='auto' validates embed output against collection vector size; duplicates fail before probe."""
        await self.manager.acreate_database("dim4_db")

        auto_mgr = RAGManager(
            RAGSettings(
                rag_dir=str(self.rag_dir),
                embedder_model="nomic-embed-text:latest",
                embedding_dims="auto",
            )
        )
        try:
            mock_ollama = AsyncMock()
            auto_mgr._ollama_client = mock_ollama

            # Duplicate database name fails fast BEFORE probing Ollama /api/embed.
            with pytest.raises(RAGError, match="already exists"):
                await auto_mgr.acreate_database("dim4_db")
            mock_ollama.embed.assert_not_awaited()

            # Loading a 4-dim DB with auto dims succeeds, then embedding with a 768-dim model raises clear RAGError.
            await auto_mgr.aload_database("dim4_db")
            mock_ollama.embed.return_value = MagicMock(embeddings=[[0.1] * 768])
            with pytest.raises(RAGError, match=r"expects 4-dimensional vectors.*produces 768-dimensional vectors"):
                await auto_mgr.search("hello", retrieval_mode="dense")
            mock_ollama.embed.assert_awaited_once_with(
                model="nomic-embed-text:latest",
                input=["hello"],
                dimensions=None,
            )
        finally:
            await auto_mgr.aclose()

    async def test_invalid_user_paths_raise_rag_error(self) -> None:
        """Unresolvable ~user and NUL paths translate to RAGError across file, directory, remove, and search."""
        self.manager._client = _mock_qdrant_client()
        self.manager._current_db = "path_db"

        for bad_path in ("~nonexistent_rag_user_xyz_99999/doc.txt", str(self.rag_dir / "bad\x00path.txt")):
            with pytest.raises(RAGError, match="Invalid path"):
                await self.manager.add_file(bad_path)
            with pytest.raises(RAGError, match="Invalid path"):
                await self.manager.add_directory(bad_path)
            with pytest.raises(RAGError, match="Invalid path"):
                await self.manager.aremove_source(bad_path)
        with pytest.raises(RAGError, match="Invalid path"):
            await self.manager.search(
                "query", path_prefix="~nonexistent_rag_user_xyz_99999/doc.txt", retrieval_mode="lexical"
            )

    async def test_neighbor_expansion_deduplicates_overlap_and_tracks_chunk_and_page_ranges(self) -> None:
        """Neighbor expansion deduplicates overlapping text and sets chunk_start/chunk_end and page/page_end."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            text_file = Path(docs_tmp) / "overlap.txt"
            text_file.write_text(
                "Alpha beta gamma delta epsilon.\n"
                "Zeta eta theta iota kappa.\n"
                "Lambda mu nu xi omicron.\n"
                "Pi rho sigma tau upsilon.\n",
                encoding="utf-8",
            )
            pdf_file = Path(docs_tmp) / "multipage.pdf"
            pdf_file.write_bytes(
                _build_pdf_bytes(
                    [
                        "Page one intro marker_p1.",
                        "Page two target marker_p2.",
                        "Page three outro marker_p3.",
                    ]
                )
            )

            mgr = RAGManager(
                RAGSettings(
                    rag_dir=str(self.rag_dir),
                    chunk_size=55,
                    chunk_overlap=25,
                    embedding_dims=4,
                    neighbor_window=0,
                )
            )
            try:
                await mgr.acreate_database("overlap_db")
                await mgr.aload_database("overlap_db")

                with patch.object(
                    RAGManager, "_embed_texts", AsyncMock(side_effect=lambda ts: [[1.0, 0.0, 0.0, 0.0]] * len(ts))
                ):
                    added = await mgr.add_file(str(text_file))
                    assert added["chunks"] >= 3
                    pdf_added = await mgr.add_file(str(pdf_file))
                    assert pdf_added["chunks"] == 3

                hits = await mgr.search("Zeta", top_k=1, retrieval_mode="lexical", expand_neighbors=True)
                assert len(hits) == 1
                merged = hits[0]
                assert merged["expanded"] is True
                assert merged["chunk_start"] == 0
                assert merged["chunk_end"] == 2
                # Overlapping line "Lambda mu nu xi omicron." must appear exactly once after deduplication!
                assert merged["content"].count("Lambda mu nu xi omicron.") == 1

                pdf_hits = await mgr.search("marker_p2", top_k=1, retrieval_mode="lexical", expand_neighbors=True)
                assert len(pdf_hits) == 1
                pdf_merged = pdf_hits[0]
                assert pdf_merged["expanded"] is True
                assert pdf_merged["chunk_start"] == 0
                assert pdf_merged["chunk_end"] == 2
                assert pdf_merged["page"] == 1
                assert pdf_merged["page_end"] == 3
                assert "marker_p1" in pdf_merged["content"]
                assert "marker_p3" in pdf_merged["content"]
            finally:
                await mgr.aclose()


if __name__ == "__main__":
    unittest.main()
