from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ollama_agent.rag.manager import (
    RAGError,
    RAGManager,
    _generate_point_id,
    _validate_name,
)
from ollama_agent.settings import RAGSettings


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

    def test_validate_database_name(self) -> None:
        assert _validate_name("docs_v1") == "docs_v1"
        with pytest.raises(RAGError):
            _validate_name("invalid name with spaces")

    def test_generate_point_id_deterministic(self) -> None:
        id1 = _generate_point_id("/path/to/file.py", 0)
        id2 = _generate_point_id("/path/to/file.py", 0)
        id3 = _generate_point_id("/path/to/file.py", 1)

        assert id1 == id2
        assert id1 != id3

    def test_chunk_text_short(self) -> None:
        text = "Hello world short"
        chunks = self.manager._chunk_text(text)
        assert chunks == [text]

    def test_chunk_text_long_paragraphs(self) -> None:
        text = " ".join(f"Token{i:03d}" for i in range(40))
        assert len(text) > self.settings.chunk_size

        chunks = self.manager._chunk_text(text)
        assert len(chunks) > 1
        assert all(len(c) <= self.settings.chunk_size for c in chunks)
        # Adjacent chunks must share overlapping tail/head tokens per chunk_overlap=20.
        overlap_tokens = set(chunks[0].split()) & set(chunks[1].split())
        assert overlap_tokens

    def test_read_file_encodings(self) -> None:
        # UTF-8
        f_utf8 = self.rag_dir / "test_utf8.txt"
        f_utf8.write_text("Hello UTF-8 world!", encoding="utf-8")
        assert self.manager._read_file(f_utf8) == "Hello UTF-8 world!"

        # Non-UTF-8 content fails loudly
        f_latin = self.rag_dir / "test_latin.txt"
        f_latin.write_bytes("Café".encode("latin-1"))
        with pytest.raises(RAGError):
            self.manager._read_file(f_latin)

    def test_read_file_extensionless_and_size_limit(self) -> None:
        dockerfile = self.rag_dir / "Dockerfile"
        dockerfile.write_text("FROM python:3.11-slim\n", encoding="utf-8")
        assert self.manager._read_file(dockerfile) == "FROM python:3.11-slim\n"

        env_example = self.rag_dir / ".env.example"
        env_example.write_text("API_KEY=changeme\n", encoding="utf-8")
        assert self.manager._read_file(env_example) == "API_KEY=changeme\n"

        secret_env = self.rag_dir / ".env"
        secret_env.write_text("API_KEY=real_secret\n", encoding="utf-8")
        with pytest.raises(RAGError, match="Unsupported file type"):
            self.manager._read_file(secret_env)

        large_file = self.rag_dir / "big.txt"
        large_file.write_text("x" * 128, encoding="utf-8")
        with (
            patch("ollama_agent.rag.manager.MAX_RAG_FILE_SIZE", 64),
            pytest.raises(RAGError, match="File too large"),
        ):
            self.manager._read_file(large_file)

    def test_read_file_unsupported_extension(self) -> None:
        f_bin = self.rag_dir / "test.bin"
        f_bin.write_bytes(b"\x00\x01\x02")
        with pytest.raises(RAGError):
            self.manager._read_file(f_bin)

    def test_read_file_os_error(self) -> None:
        missing = self.rag_dir / "nonexistent.txt"
        with pytest.raises(RAGError):
            self.manager._read_file(missing)

    def test_database_crud(self) -> None:
        with patch("ollama_agent.rag.manager.QdrantClient") as mock_qdrant_cls:
            mock_client = MagicMock()
            mock_qdrant_cls.return_value = mock_client

            name = self.manager.create_database("knowledge")
            assert name == "knowledge"
            assert (self.rag_dir / "knowledge").exists()
            mock_qdrant_cls.assert_called_with(
                path=str(self.rag_dir / "knowledge"),
                force_disable_check_same_thread=True,
            )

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

    def test_create_database_error_cleans_up_client_before_rmtree(self) -> None:
        calls: list[str] = []
        mock_client = MagicMock()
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
        mock_client = MagicMock()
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
        client_a = MagicMock()
        client_b = MagicMock()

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
        mock_qdrant = MagicMock()
        mock_qdrant.close.side_effect = RuntimeError("close error")
        self.manager._client = mock_qdrant
        self.manager._current_db = "open_db"

        with pytest.raises(RuntimeError, match="close error"):
            self.manager.unload()

        assert self.manager._client is None
        assert self.manager.current_database is None

    async def test_aclose_releases_embedder_even_when_unload_raises(self) -> None:
        mock_qdrant = MagicMock()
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
        mock_qdrant = MagicMock()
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

    async def test_add_file_and_search(self) -> None:
        doc = self.rag_dir / "doc.txt"
        doc.write_text("LangChain and LangGraph are framework libraries for building agents.", encoding="utf-8")

        mock_client = MagicMock()
        mock_hit = MagicMock()
        mock_hit.payload = {
            "content": "LangChain and LangGraph are framework libraries",
            "source": str(doc),
            "filename": "doc.txt",
        }
        mock_hit.score = 0.92
        mock_resp = MagicMock(points=[mock_hit])
        mock_client.query_points.return_value = mock_resp

        self.manager._client = mock_client
        self.manager._current_db = "test_db"

        with patch.object(RAGManager, "_get_embeddings", AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])):
            res = await self.manager.add_file(str(doc))
            assert res["chunks"] == 1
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
        client = MagicMock()
        hit = MagicMock()
        hit.payload = {"content": "c"}  # missing filename and source
        hit.id = 1
        hit.score = 0.5
        client.query_points.return_value = MagicMock(points=[hit])
        self.manager._client = client
        with (
            patch.object(RAGManager, "_get_embeddings", AsyncMock(return_value=[[0.0, 0.0, 0.0, 0.0]])),
            pytest.raises(RAGError),
        ):
            await self.manager.search("q")

    async def test_add_file_rejects_unsupported_extension(self) -> None:
        doc = self.rag_dir / "data.xyz"
        doc.write_text("content", encoding="utf-8")
        self.manager._client = MagicMock()
        self.manager._current_db = "test_db"
        with pytest.raises(RAGError):
            await self.manager.add_file(str(doc))

    async def test_add_file_keeps_points_when_embeddings_fail(self) -> None:
        doc = self.rag_dir / "doc.txt"
        doc.write_text("Some content for indexing.", encoding="utf-8")
        self.manager._client = MagicMock()
        self.manager._current_db = "test_db"

        with (
            patch.object(RAGManager, "_delete_source_points") as mock_delete,
            patch.object(RAGManager, "_get_embeddings", AsyncMock(side_effect=RAGError("Ollama down"))),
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

        self.manager._client = MagicMock()
        self.manager._current_db = "prune_db"

        with patch.object(
            RAGManager, "_get_embeddings", AsyncMock(side_effect=lambda chunks: [[0.1, 0.2, 0.3, 0.4]] * len(chunks))
        ):
            res = await self.manager.add_directory(str(sub_dir))

        assert res == {"added": 3, "failed": 0, "skipped": 0, "truncated": False}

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

        self.manager._client = MagicMock()
        self.manager._current_db = "symlink_db"

        with patch.object(
            RAGManager, "_get_embeddings", AsyncMock(side_effect=lambda chunks: [[0.1, 0.2, 0.3, 0.4]] * len(chunks))
        ):
            res = await self.manager.add_directory(str(sub_dir))

        assert res == {"added": 1, "failed": 0, "skipped": 0, "truncated": False}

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

        mock_client = MagicMock()
        self.manager._client = mock_client
        self.manager._current_db = "dir_db"

        with patch.object(
            RAGManager, "_get_embeddings", AsyncMock(side_effect=lambda chunks: [[0.1, 0.2, 0.3, 0.4]] * len(chunks))
        ):
            res = await self.manager.add_directory(str(sub_dir))
            assert res == {"added": 2, "skipped": 1, "failed": 1, "truncated": False}

        with pytest.raises(RAGError):
            await self.manager.add_directory(str(self.rag_dir / "nonexistent_dir"))

        with pytest.raises(RAGError):
            await self.manager.add_directory(str(f1))

        with patch.object(RAGManager, "_get_embeddings", AsyncMock(side_effect=RAGError("Ollama connection failed"))):
            results = await self.manager.add_directory(str(sub_dir))
        assert results["failed"] >= 1

        self.manager.unload()
        with pytest.raises(RAGError):
            await self.manager.add_file(str(f1))

    async def test_delete_source_points(self) -> None:
        mock_client = MagicMock()
        await self.manager._delete_source_points(mock_client, "/path/to/file.py")
        mock_client.delete.assert_called_once()

    async def test_get_embeddings_batching_and_validation_errors(self) -> None:
        texts = [f"Text chunk {i}" for i in range(250)]
        mock_response = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]] * 100)
        mock_response_rem = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]] * 50)
        self.manager._ollama_client = AsyncMock()
        self.manager._ollama_client.embed.side_effect = [
            mock_response,
            mock_response,
            mock_response_rem,
        ]

        embeddings = await self.manager._get_embeddings(texts)
        assert len(embeddings) == 250
        assert self.manager._ollama_client.embed.call_count == 3

        # Wrong vector count
        self.manager._ollama_client.embed.side_effect = None
        self.manager._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2, 0.3, 0.4]])
        with pytest.raises(RAGError, match="returned 1 vectors for 2 inputs"):
            await self.manager._get_embeddings(["a", "b"])

        # Wrong embedding dimension
        self.manager._ollama_client.embed.return_value = MagicMock(embeddings=[[0.1, 0.2]])
        with pytest.raises(RAGError, match="dimension mismatch"):
            await self.manager._get_embeddings(["a"])

    async def test_add_directory_cap_counts_remaining_skipped_and_sets_truncated(self) -> None:
        sub_dir = self.rag_dir / "cap_dir"
        sub_dir.mkdir()
        (sub_dir / "00_ignored.bin").write_bytes(b"\x00\x01")
        (sub_dir / "01_a.md").write_text("# A", encoding="utf-8")
        (sub_dir / "02_b.md").write_text("# B", encoding="utf-8")
        (sub_dir / "03_c.md").write_text("# C", encoding="utf-8")

        self.manager._client = MagicMock()
        self.manager._current_db = "cap_db"

        with (
            patch("ollama_agent.rag.manager.MAX_INDEXED_FILES", 1),
            patch.object(RAGManager, "_get_embeddings", AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])),
            patch("ollama_agent.rag.manager.logger.warning") as mock_warn,
        ):
            results = await self.manager.add_directory(str(sub_dir))

        assert results == {"added": 1, "failed": 0, "skipped": 3, "truncated": True}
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
                vectors: list[list[float]] = []
                for text in texts:
                    if "Alpha" in text or "vector" in text:
                        vectors.append([1.0, 0.0, 0.0, 0.0])
                    else:
                        vectors.append([0.0, 1.0, 0.0, 0.0])
                return vectors

            await self.manager.acreate_database("real_db")
            await self.manager.aload_database("real_db")
            assert self.manager.current_database == "real_db"

            with patch.object(RAGManager, "_get_embeddings", side_effect=fake_embed):
                add_alpha = await self.manager.add_file(str(alpha_file))
                assert add_alpha == {"file": str(alpha_file.resolve()), "chunks": 1}
                await self.manager.add_file(str(beta_file))
                # Re-indexing alpha_file must replace existing points rather than duplicating them.
                await self.manager.add_file(str(alpha_file))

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

                dbs = await self.manager.alist_databases()
                assert dbs == [{"name": "real_db", "chunks": 2, "active": True}]

                # Default score_threshold=None returns both documents ordered by cosine similarity.
                hits = await self.manager.search("vector search", top_k=5)
                assert len(hits) == 2
                assert hits[0]["filename"] == "alpha.md"
                assert hits[0]["source"] == str(alpha_file.resolve())
                assert hits[0]["content"] == "Alpha architecture guide for vector search."
                assert hits[0]["score"] > 0.99
                assert hits[1]["filename"] == "beta.md"
                assert hits[1]["score"] < 0.01

                # Explicit score_threshold filters out orthogonal/low-similarity hits.
                self.settings.score_threshold = 0.5
                filtered_hits = await self.manager.search("vector search", top_k=5)
                assert len(filtered_hits) == 1
                assert filtered_hits[0]["filename"] == "alpha.md"

            await self.manager.adelete_database("real_db")
            assert self.manager.current_database is None
            assert not (self.rag_dir / "real_db").exists()
            await self.manager.aclose()

    async def test_reindex_preserves_old_chunks_on_upsert_failure_and_prunes_stale_chunks(self) -> None:
        """Upsert runs before deleting stale chunks, so upsert failure preserves old chunks."""
        with tempfile.TemporaryDirectory() as docs_tmp:
            doc = Path(docs_tmp) / "guide.md"
            # Initially long enough to produce multiple chunks (chunk_size=100, overlap=20).
            doc.write_text(" ".join(f"OriginalChunkToken{i:03d}" for i in range(30)), encoding="utf-8")

            await self.manager.acreate_database("atomic_db")
            await self.manager.aload_database("atomic_db")

            with patch.object(
                RAGManager,
                "_get_embeddings",
                AsyncMock(side_effect=lambda chunks: [[1.0, 0.0, 0.0, 0.0]] * len(chunks)),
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
                hits_after_fail = await self.manager.search("OriginalChunkToken", top_k=10)
                assert len(hits_after_fail) == initial["chunks"]
                assert all("OriginalChunkToken" in h["content"] for h in hits_after_fail)

                # Subsequent successful re-index with fewer chunks overwrites chunk 0 and prunes stale chunks.
                updated = await self.manager.add_file(str(doc))
                assert updated["chunks"] == 1
                dbs_after_ok = await self.manager.alist_databases()
                assert dbs_after_ok == [{"name": "atomic_db", "chunks": 1, "active": True}]
                hits_after_ok = await self.manager.search("Updated", top_k=10)
                assert len(hits_after_ok) == 1
                assert hits_after_ok[0]["content"] == "Updated single short chunk."

            await self.manager.aclose()


if __name__ == "__main__":
    unittest.main()
