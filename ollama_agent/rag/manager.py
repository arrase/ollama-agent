"""RAG manager for document storage and retrieval using Qdrant."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchValue,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from ..core.common import validate_identifier
from ..core.models import create_ollama_async_client
from ..i18n import _
from ..settings import RAGSettings

logger = logging.getLogger(__name__)
_P = ParamSpec("_P")
_T = TypeVar("_T")


def _validate_name(name: str) -> str:
    """Validate database name."""
    try:
        return validate_identifier(name, "name")
    except ValueError as e:
        raise RAGError(str(e)) from e


def _generate_point_id(source: str, chunk_index: int) -> str:
    """Generate a unique point ID as a UUID string from source and chunk index."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{chunk_index}"))


SUPPORTED_RAG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".sh",
        ".yaml",
        ".yml",
        ".json",
        ".xml",
        ".md",
        ".txt",
        ".toml",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".go",
        ".rs",
        ".css",
        ".html",
        ".sql",
        ".ini",
        ".cfg",
        ".properties",
        ".java",
        ".kt",
        ".gradle",
        ".bat",
        ".ps1",
        ".csv",
        ".rst",
    }
)

SUPPORTED_RAG_FILENAMES: frozenset[str] = frozenset(
    {
        "dockerfile",
        "makefile",
        "readme",
        "license",
        "licence",
        "changelog",
        "procfile",
        "justfile",
        "gemfile",
        "rakefile",
        "vagrantfile",
        "containerfile",
        "cmakelists.txt",
        ".env.example",
        ".gitignore",
        ".dockerignore",
        ".editorconfig",
    }
)

_EXCLUDED_RAG_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
        "site",
    }
)

# Bounds a single `add_directory` batch so pointing it at a virtualenv or a data dump
# cannot embed an unbounded tree.
MAX_INDEXED_FILES = 2000
MAX_RAG_FILE_SIZE = 10 * 1024 * 1024
_EMBEDDING_BATCH_SIZE = 100

_REQUIRED_PAYLOAD_KEYS: frozenset[str] = frozenset({"content", "filename", "source"})


def _is_supported_rag_file(path: Path) -> bool:
    """Return whether *path* is an indexable text file by extension or filename."""
    return path.suffix.lower() in SUPPORTED_RAG_EXTENSIONS or path.name.lower() in SUPPORTED_RAG_FILENAMES


def _walk_files(root: Path) -> list[Path]:
    """Walk *root* deterministically while pruning build/VCS/virtualenv directories."""
    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_RAG_DIRS)
        base = Path(dirpath)
        for filename in sorted(filenames):
            file_path = base / filename
            if not file_path.is_symlink() and file_path.is_file():
                collected.append(file_path)
    return collected


class RAGError(RuntimeError):
    """Base exception for RAG operations."""


class RAGManager:
    """Manages RAG databases with Qdrant vector storage."""

    __slots__ = ("_client", "_client_lock", "_current_db", "_ollama_client", "_rag_dir", "settings")

    COLLECTION_NAME = "documents"

    def __init__(self, settings: RAGSettings) -> None:
        self.settings = settings
        self._rag_dir = Path(self.settings.rag_dir).expanduser().resolve()
        self._rag_dir.mkdir(parents=True, exist_ok=True)
        self._client: QdrantClient | None = None
        self._client_lock = threading.RLock()
        self._current_db: str | None = None
        # Created on first use: a manager that only lists or deletes databases must not
        # hold an httpx connection pool open.
        self._ollama_client: ollama.AsyncClient | None = None

    def _run_locked(self, fn: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
        with self._client_lock:
            return fn(*args, **kwargs)

    def _embedder(self) -> ollama.AsyncClient:
        if self._ollama_client is None:
            self._ollama_client = create_ollama_async_client(self.settings.embedder_base_url)
        return self._ollama_client

    @property
    def current_database(self) -> str | None:
        """Return the name of the currently loaded database."""
        return self._current_db

    def _db_path(self, name: str) -> Path:
        """Get the path for a database directory."""
        return self._rag_dir / name

    def _ensure_loaded(self) -> QdrantClient:
        """Ensure a database is loaded and return the client."""
        if self._client is None:
            raise RAGError(_("No RAG database loaded. Use /rag load <name> first."))
        return self._client

    def list_database_names(self) -> list[str]:
        """List the names of all available RAG database directories."""
        return sorted(path.name for path in self._rag_dir.iterdir() if path.is_dir())

    def list_databases(self) -> list[dict[str, Any]]:
        """List all available RAG databases."""
        with self._client_lock:
            dbs = []
            for path in sorted(self._rag_dir.iterdir()):
                if not path.is_dir():
                    continue
                is_active = path.name == self._current_db
                chunks = None
                if is_active:
                    client = self._ensure_loaded()
                    try:
                        info = client.get_collection(self.COLLECTION_NAME)
                        chunks = info.points_count
                    except Exception as e:
                        raise RAGError(_("Failed to get collection info: {e}", e=e)) from e
                dbs.append(
                    {
                        "name": path.name,
                        "chunks": chunks,
                        "active": is_active,
                    }
                )
            return dbs

    async def alist_databases(self) -> list[dict[str, Any]]:
        """List all available RAG databases without blocking the event loop."""
        return await asyncio.to_thread(self.list_databases)

    def create_database(self, name: str) -> str:
        """Create a new RAG database."""
        name = _validate_name(name)
        db_path = self._db_path(name)

        with self._client_lock:
            try:
                db_path.mkdir(exist_ok=False)
            except FileExistsError as e:
                raise RAGError(_("Database '{name}' already exists", name=name)) from e

            client: QdrantClient | None = None
            try:
                client = QdrantClient(path=str(db_path), force_disable_check_same_thread=True)
                client.create_collection(
                    collection_name=self.COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=self.settings.embedding_dims,
                        distance=Distance.COSINE,
                    ),
                )
            except BaseException as e:
                # The client must be closed before the storage directory is removed: Qdrant
                # keeps it locked while open (notably on Windows).
                if client is not None:
                    client.close()
                shutil.rmtree(db_path, ignore_errors=True)
                if isinstance(e, Exception):
                    raise RAGError(_("Failed to create database '{name}': {e}", name=name, e=e)) from e
                raise
            else:
                client.close()

        logger.info("Created RAG database: %s", name)
        return name

    async def acreate_database(self, name: str) -> str:
        """Create a new RAG database without blocking the event loop."""
        return await asyncio.to_thread(self.create_database, name)

    def delete_database(self, name: str) -> None:
        """Delete a RAG database."""
        name = _validate_name(name)
        db_path = self._db_path(name)

        with self._client_lock:
            if not db_path.exists():
                raise RAGError(_("Database '{name}' not found", name=name))

            # Unload if currently active
            if self._current_db == name:
                self.unload()

            # Remove directory
            shutil.rmtree(db_path)

        logger.info("Deleted RAG database: %s", name)

    async def adelete_database(self, name: str) -> None:
        """Delete a RAG database without blocking the event loop."""
        await asyncio.to_thread(self.delete_database, name)

    def load_database(self, name: str) -> None:
        """Load a RAG database for use."""
        name = _validate_name(name)
        db_path = self._db_path(name)

        with self._client_lock:
            if not db_path.exists():
                raise RAGError(_("Database '{name}' not found", name=name))

            if self._current_db == name and self._client is not None:
                return

            try:
                new_client = QdrantClient(path=str(db_path), force_disable_check_same_thread=True)
            except Exception as e:
                raise RAGError(_("Failed to load database '{name}': {e}", name=name, e=e)) from e

            previous_client = self._client
            self._client = new_client
            self._current_db = name
            if previous_client is not None:
                previous_client.close()

        logger.info("Loaded RAG database: %s", name)

    async def aload_database(self, name: str) -> None:
        """Load a RAG database without blocking the event loop."""
        await asyncio.to_thread(self.load_database, name)

    def unload(self) -> None:
        """Unload the current database."""
        with self._client_lock:
            client, self._client, self._current_db = self._client, None, None
            if client is not None:
                client.close()

    async def aunload(self) -> None:
        """Unload the current database without blocking the event loop."""
        await asyncio.to_thread(self.unload)

    async def aclose(self) -> None:
        """Release every client owned by this manager."""
        try:
            await self.aunload()
        finally:
            ollama_client, self._ollama_client = self._ollama_client, None
            if ollama_client is not None:
                await ollama_client.close()  # type: ignore[no-untyped-call]

    async def _index_chunks(self, client: QdrantClient, path: Path, chunks: list[str]) -> None:
        """Generate embeddings and upsert points for chunks of a file."""
        embeddings = await self._get_embeddings(chunks)
        source = str(path)
        point_ids = [_generate_point_id(source, i) for i in range(len(chunks))]
        points = [
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "content": chunk,
                    "source": source,
                    "filename": path.name,
                },
            )
            for point_id, chunk, embedding in zip(point_ids, chunks, embeddings, strict=True)
        ]
        try:
            await asyncio.to_thread(
                self._run_locked,
                client.upsert,
                collection_name=self.COLLECTION_NAME,
                points=points,
            )
        except Exception as e:
            raise RAGError(_("Failed to upsert points into vector database: {e}", e=e)) from e
        await self._delete_source_points(client, source, exclude_ids=point_ids)

    async def add_file(self, file_path: str) -> dict[str, Any]:
        """Add a file to the current RAG database."""
        client = self._ensure_loaded()
        path = Path(file_path).expanduser().resolve()

        if not path.exists():
            raise RAGError(_("File not found: {file_path}", file_path=file_path))

        if not path.is_file():
            raise RAGError(_("Not a file: {file_path}", file_path=file_path))

        # Read file content and chunk off the event loop
        content = await asyncio.to_thread(self._read_file, path)
        if not content.strip():
            raise RAGError(_("File is empty: {file_path}", file_path=file_path))

        chunks = await asyncio.to_thread(self._chunk_text, content)

        await self._index_chunks(client, path, chunks)

        logger.info("Added file to RAG: %s (%d chunks)", path.name, len(chunks))
        return {
            "file": str(path),
            "chunks": len(chunks),
        }

    async def add_directory(self, dir_path: str) -> dict[str, Any]:
        """Add all files from a directory to the current RAG database."""
        client = self._ensure_loaded()
        path = Path(dir_path).expanduser().resolve()

        if not path.exists():
            raise RAGError(_("Directory not found: {dir_path}", dir_path=dir_path))

        if not path.is_dir():
            raise RAGError(_("Not a directory: {dir_path}", dir_path=dir_path))

        results: dict[str, Any] = {"added": 0, "failed": 0, "skipped": 0, "truncated": False}
        files = await asyncio.to_thread(_walk_files, path)

        for idx, file_path in enumerate(files):
            if not _is_supported_rag_file(file_path):
                results["skipped"] += 1
                continue

            if results["added"] >= MAX_INDEXED_FILES:
                remaining = len(files) - idx
                results["skipped"] += remaining
                results["truncated"] = True
                logger.warning(
                    "Reached the %d file cap; skipping %d remaining files in %s",
                    MAX_INDEXED_FILES,
                    remaining,
                    path,
                )
                break

            # Isolate per-file failures: one bad file (or a transient embedder error)
            # must not abort the whole batch after a partial ingest.
            try:
                content = await asyncio.to_thread(self._read_file, file_path)
                if not content.strip():
                    results["skipped"] += 1
                    continue
                chunks = await asyncio.to_thread(self._chunk_text, content)
                await self._index_chunks(client, file_path, chunks)
            except RAGError as e:
                logger.warning("Failed to index %s: %s", file_path, e)
                results["failed"] += 1
                continue

            results["added"] += 1
            logger.info("Added file to RAG from batch: %s (%d chunks)", file_path.name, len(chunks))

        return results

    def _query_points(self, query_embedding: list[float], limit: int) -> list[ScoredPoint]:
        with self._client_lock:
            client = self._ensure_loaded()
            score_threshold = None if self.settings.score_threshold is None else float(self.settings.score_threshold)
            try:
                response = client.query_points(
                    collection_name=self.COLLECTION_NAME,
                    query=query_embedding,
                    limit=limit,
                    with_payload=True,
                    score_threshold=score_threshold,
                )
            except Exception as e:
                raise RAGError(_("Failed to query vector database: {e}", e=e)) from e
            return response.points

    async def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Search the RAG database for relevant documents."""
        if not query.strip():
            raise RAGError(_("Search query cannot be empty."))
        limit = self.settings.default_top_k if top_k is None else top_k
        if limit <= 0:
            raise RAGError(_("Limit must be greater than 0"))

        self._ensure_loaded()

        # Get query embedding outside the Qdrant lock so concurrent embeddings aren't serialized.
        query_embedding = (await self._get_embeddings([query]))[0]

        # Qdrant local mode is blocking, so it must not run on the event loop.
        points = await asyncio.to_thread(self._query_points, query_embedding, limit)

        results: list[dict[str, Any]] = []
        for hit in points:
            payload = hit.payload
            if not isinstance(payload, dict):
                raise RAGError(_("Malformed payload in search result for point {id}", id=hit.id))
            missing = _REQUIRED_PAYLOAD_KEYS - payload.keys()
            if missing:
                raise RAGError(
                    _(
                        "Malformed payload in search result for point {id}: missing {keys}",
                        id=hit.id,
                        keys=", ".join(sorted(missing)),
                    )
                )
            results.append(
                {
                    "content": payload["content"],
                    "filename": payload["filename"],
                    "source": payload["source"],
                    "score": float(hit.score),
                }
            )
        return results

    async def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts using Ollama."""
        all_embeddings: list[list[float]] = []
        expected_dim = self.settings.embedding_dims
        for i in range(0, len(texts), _EMBEDDING_BATCH_SIZE):
            batch_texts = texts[i : i + _EMBEDDING_BATCH_SIZE]
            try:
                response = await self._embedder().embed(
                    model=self.settings.embedder_model,
                    input=batch_texts,
                )
            except Exception as e:
                raise RAGError(_("Failed to generate embeddings: {e}", e=e)) from e
            embeddings: list[list[float]] = [list(vec) for vec in response.embeddings]

            if len(embeddings) != len(batch_texts):
                raise RAGError(
                    _(
                        "Embedding generation returned {actual} vectors for {expected} inputs",
                        actual=len(embeddings),
                        expected=len(batch_texts),
                    )
                )

            for idx, vec in enumerate(embeddings):
                if len(vec) != expected_dim:
                    raise RAGError(
                        _(
                            "Embedding dimension mismatch for text {idx}: got {actual}, expected {expected}",
                            idx=i + idx,
                            actual=len(vec),
                            expected=expected_dim,
                        )
                    )
            all_embeddings.extend(embeddings)
        return all_embeddings

    async def _delete_source_points(
        self,
        client: QdrantClient,
        source: str,
        exclude_ids: Sequence[str] = (),
    ) -> None:
        """Delete points previously indexed for a given source path, keeping *exclude_ids*."""
        filt = Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source))],
            must_not=[HasIdCondition(has_id=list(exclude_ids))] if exclude_ids else None,
        )
        try:
            await asyncio.to_thread(
                self._run_locked,
                client.delete,
                collection_name=self.COLLECTION_NAME,
                points_selector=filt,
                wait=True,
            )
        except Exception as e:
            raise RAGError(_("Failed to delete existing points for source '{source}': {e}", source=source, e=e)) from e

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into chunks with overlap."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return splitter.split_text(text)

    def _read_file(self, path: Path) -> str:
        """Read file content as UTF-8, enforcing supported types and file size limits."""
        if not _is_supported_rag_file(path):
            raise RAGError(_("Unsupported file type: {file_path}", file_path=path))
        try:
            file_size = path.stat().st_size
            if file_size > MAX_RAG_FILE_SIZE:
                raise RAGError(
                    _(
                        "File too large: {file_path} ({file_size} bytes, limit is {max_file_size} bytes)",
                        file_path=path,
                        file_size=file_size,
                        max_file_size=MAX_RAG_FILE_SIZE,
                    )
                )
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            raise RAGError(_("Could not decode file: {path}", path=path)) from e
        except OSError as e:
            raise RAGError(_("Failed to read file {file_path}: {e}", file_path=path, e=e)) from e
