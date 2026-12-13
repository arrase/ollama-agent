"""RAG manager for document storage and retrieval using Qdrant."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    NearestQuery,
    PointStruct,
    Prefetch,
    Record,
    Rrf,
    RrfQuery,
    ScoredPoint,
    TextQuery,
    VectorParams,
)

from ..core.common import validate_identifier
from ..core.models import create_ollama_async_client
from ..i18n import _
from ..settings import RAGSettings
from .documents import (
    MAX_INDEXED_FILES,
    MAX_RAG_FILE_SIZE,
    SUPPORTED_RAG_EXTENSIONS,
    SUPPORTED_RAG_FILENAMES,
    DocumentChunk,
    LoadedDocument,
    is_supported_rag_file,
    load_document,
    walk_files,
)
from .embeddings import (
    EmbeddingPrefixes,
    format_document_text,
    format_query_text,
    resolve_embedding_prefixes,
)
from .errors import RAGError
from .retrieval import (
    TEXT_INDEX_SCHEMA,
    aggregate_indexed_hashes,
    aggregate_sources,
    build_dense_query,
    build_file_points,
    build_search_filter,
    build_source_filter,
    collect_neighbor_ids,
    format_corpus_manifest,
    format_hit,
    is_int,
    merge_neighbors,
    neighbor_span,
    normalize_path_prefix,
    resolve_clean_source_hash,
    select_hits,
    validate_embeddings_batch,
)
from .splitter import split_document

logger = logging.getLogger(__name__)

_EMBEDDING_BATCH_SIZE = 100
_SCROLL_BATCH_SIZE = 256
_SCHEMA_VERSION = 2
_LOG_FAILED_INDEX = "Failed to index %s: %s"
_EMBED_ERR_MSG = "Failed to generate embeddings: {e}"
_DETECT_DIMS_ERR_MSG = "Could not detect embedding dimensions for model '{model}'. Set rag.embedding_dims explicitly."
_META_EMBEDDER_MODEL = "embedder_model"
_META_QUERY_PREFIX = "query_prefix"
_META_DOCUMENT_PREFIX = "document_prefix"
_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.TimeoutException,
    ConnectionError,
    TimeoutError,
)


def _validate_name(name: str) -> str:
    """Validate database name."""
    try:
        return validate_identifier(name, "name")
    except ValueError as e:
        raise RAGError(str(e)) from e


def _resolve_user_path(raw: str) -> Path:
    """Expand and resolve a user-supplied filesystem path, translating path errors to RAGError."""
    try:
        return Path(raw).expanduser().resolve()
    except (RuntimeError, OSError, ValueError) as e:
        raise RAGError(_("Invalid path '{path}': {e}", path=raw, e=e)) from e


def _is_transport_error(exc: BaseException) -> bool:
    """Return whether *exc* was caused by an underlying network or timeout failure."""
    cause = exc.__cause__
    while cause is not None:
        if isinstance(cause, _TRANSPORT_ERRORS):
            return True
        cause = cause.__cause__
    return False


class _DimensionMismatchError(RAGError):
    """Raised when an embedding model's vector dimensionality mismatches the loaded collection."""


class RAGManager:
    """Manages RAG databases with Qdrant vector storage."""

    __slots__ = (
        "_client",
        "_client_lock",
        "_collection_metadata",
        "_collection_vector_size",
        "_current_db",
        "_manifest_cache",
        "_model_mismatch_warning",
        "_ollama_client",
        "_prefixes",
        "_rag_dir",
        "settings",
    )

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
        self._prefixes: EmbeddingPrefixes = resolve_embedding_prefixes(
            settings.query_prefix,
            settings.document_prefix,
        )
        self._collection_metadata: dict[str, Any] = {}
        self._collection_vector_size: int | None = None
        self._model_mismatch_warning: str | None = None
        self._manifest_cache: list[dict[str, Any]] | None = None

    @property
    def _index_signature(self) -> str:
        """Fingerprint the active embedding model, document prefix, and chunking settings."""
        raw = (
            f"{self.settings.embedder_model}|{self._prefixes.document_template}|"
            f"{self.settings.chunk_size}|{self.settings.chunk_overlap}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _embedder(self) -> ollama.AsyncClient:
        if self._ollama_client is None:
            self._ollama_client = create_ollama_async_client(self.settings.embedder_base_url)
        return self._ollama_client

    @property
    def _request_dimensions(self) -> int | None:
        """Return explicit embedding dimensions for Matryoshka truncation, or ``None`` for ``auto``."""
        return self.settings.embedding_dims if isinstance(self.settings.embedding_dims, int) else None

    async def _probe_embedding_dims(self) -> int:
        """Probe Ollama /api/embed once to detect the model's native output vector dimensions."""
        try:
            response = await self._embedder().embed(
                model=self.settings.embedder_model,
                input="probe",
            )
        except Exception as e:
            raise RAGError(_(_EMBED_ERR_MSG, e=e)) from e
        if not response.embeddings or not response.embeddings[0]:
            raise RAGError(_(_DETECT_DIMS_ERR_MSG, model=self.settings.embedder_model))
        return len(response.embeddings[0])

    @property
    def current_database(self) -> str | None:
        """Return the name of the currently loaded database."""
        return self._current_db

    @property
    def model_mismatch_warning(self) -> str | None:
        """Return any embedder model or prefix mismatch warning for the loaded database."""
        return self._model_mismatch_warning

    @property
    def collection_metadata(self) -> dict[str, Any]:
        """Return a copy of the loaded database's persisted collection metadata."""
        return dict(self._collection_metadata)

    def _db_path(self, name: str) -> Path:
        """Get the path for a database directory."""
        return self._rag_dir / name

    def _ensure_loaded(self) -> QdrantClient:
        """Ensure a database is loaded and return the client."""
        if self._client is None:
            raise RAGError(_("No RAG database loaded. Use /rag load <name> first."))
        return self._client

    def _ensure_active_client(self, client: QdrantClient) -> None:
        """Ensure *client* is still the active Qdrant client (must be called under ``_client_lock``)."""
        if self._client is not client:
            raise RAGError(_("Active RAG database changed during operation."))

    def _supports_prefix_pushdown(self) -> bool:
        """Return whether the loaded collection stores ``source_prefixes`` for Qdrant filter pushdown."""
        schema_version = self._collection_metadata.get("schema_version", 1)
        return is_int(schema_version) and schema_version >= _SCHEMA_VERSION

    def _build_collection_metadata(self, dims: int) -> dict[str, Any]:
        """Build persisted collection metadata for a newly created database."""
        return {
            "schema_version": _SCHEMA_VERSION,
            _META_EMBEDDER_MODEL: self.settings.embedder_model,
            "embedding_dims": dims,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            _META_QUERY_PREFIX: self._prefixes.query_template,
            _META_DOCUMENT_PREFIX: self._prefixes.document_template,
        }

    def _metadata_needs_refresh(self) -> bool:
        """Return whether persisted collection metadata diverges from current indexing settings."""
        meta = self._collection_metadata
        if not meta or self._collection_vector_size is None:
            return False
        return (
            meta.get(_META_EMBEDDER_MODEL) != self.settings.embedder_model
            or meta.get("chunk_size") != self.settings.chunk_size
            or meta.get("chunk_overlap") != self.settings.chunk_overlap
            or meta.get(_META_QUERY_PREFIX) != self._prefixes.query_template
            or meta.get(_META_DOCUMENT_PREFIX) != self._prefixes.document_template
        )

    def _maybe_refresh_collection_metadata(self, client: QdrantClient) -> None:
        """Refresh collection metadata only when every remaining point matches the active index signature."""
        with self._client_lock:
            self._ensure_active_client(client)
            if not self._metadata_needs_refresh() or self._collection_vector_size is None:
                return
            records = self._scroll_points(client, with_payload=["index_sig"])
            expected_sig = self._index_signature
            if not records or not all(
                isinstance(rec.payload, dict) and rec.payload.get("index_sig") == expected_sig for rec in records
            ):
                return
            updated = self._build_collection_metadata(self._collection_vector_size)
            try:
                client.update_collection(self.COLLECTION_NAME, metadata=updated)
            except Exception as e:
                raise RAGError(_("Failed to update collection metadata: {e}", e=e)) from e
            self._collection_metadata = updated
            self._model_mismatch_warning = None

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

    def create_database(self, name: str, *, embedding_dims: int | None = None) -> str:
        """Create a new RAG database."""
        name = _validate_name(name)
        if embedding_dims is not None:
            dims = embedding_dims
        elif isinstance(self.settings.embedding_dims, int):
            dims = self.settings.embedding_dims
        else:
            raise RAGError(_("Cannot create database synchronously with embedding_dims='auto'; use acreate_database."))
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
                    vectors_config=VectorParams(size=dims, distance=Distance.COSINE),
                )
                client.create_payload_index(
                    collection_name=self.COLLECTION_NAME,
                    field_name="content",
                    field_schema=TEXT_INDEX_SCHEMA,
                )
                client.update_collection(
                    self.COLLECTION_NAME,
                    metadata=self._build_collection_metadata(dims),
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
        name = _validate_name(name)
        if self._db_path(name).exists():
            raise RAGError(_("Database '{name}' already exists", name=name))
        if self.settings.embedding_dims == "auto":
            dims = await self._probe_embedding_dims()
        else:
            dims = self.settings.embedding_dims
        return await asyncio.to_thread(self.create_database, name, embedding_dims=dims)

    def delete_database(self, name: str) -> None:
        """Delete a RAG database."""
        name = _validate_name(name)
        db_path = self._db_path(name)

        with self._client_lock:
            if not db_path.exists():
                raise RAGError(_("Database '{name}' not found", name=name))

            if self._current_db == name:
                self.unload()

            shutil.rmtree(db_path)

        logger.info("Deleted RAG database: %s", name)

    async def adelete_database(self, name: str) -> None:
        """Delete a RAG database without blocking the event loop."""
        await asyncio.to_thread(self.delete_database, name)

    def _check_metadata_mismatch(self, metadata: dict[str, Any], name: str) -> str | None:
        """Return a localized warning if persisted embedder model or prefixes diverge from config."""
        stored_model = metadata.get(_META_EMBEDDER_MODEL)
        if isinstance(stored_model, str) and stored_model and stored_model != self.settings.embedder_model:
            logger.warning(
                "RAG database '%s' model mismatch: stored=%s configured=%s",
                name,
                stored_model,
                self.settings.embedder_model,
            )
            return _(
                "Database '{name}' was created with '{stored}', but current embedder_model is '{configured}'. "
                "Search quality may degrade; consider re-indexing.",
                name=name,
                stored=stored_model,
                configured=self.settings.embedder_model,
            )

        stored_query = metadata.get(_META_QUERY_PREFIX)
        stored_doc = metadata.get(_META_DOCUMENT_PREFIX)
        query_mismatch = isinstance(stored_query, str) and stored_query != self._prefixes.query_template
        doc_mismatch = isinstance(stored_doc, str) and stored_doc != self._prefixes.document_template
        if query_mismatch or doc_mismatch:
            logger.warning(
                "RAG database '%s' prefix mismatch: stored=(%r, %r) configured=(%r, %r)",
                name,
                stored_query,
                stored_doc,
                self._prefixes.query_template,
                self._prefixes.document_template,
            )
            return _(
                "Database '{name}' was created with different embedding prefixes than the current configuration. "
                "Search quality may degrade; consider re-indexing.",
                name=name,
            )
        return None

    def _prepare_loaded_client(self, client: QdrantClient, name: str) -> tuple[dict[str, Any], str | None, int | None]:
        """Ensure BM25 text index exists and validate collection dimensions and metadata."""
        try:
            client.create_payload_index(
                collection_name=self.COLLECTION_NAME,
                field_name="content",
                field_schema=TEXT_INDEX_SCHEMA,
            )
            info = client.get_collection(self.COLLECTION_NAME)
        except Exception as e:
            raise RAGError(_("Failed to load database '{name}': {e}", name=name, e=e)) from e

        vectors = info.config.params.vectors
        vector_size: int | None = vectors.size if isinstance(vectors, VectorParams) else None
        if (
            vector_size is not None
            and isinstance(self.settings.embedding_dims, int)
            and vector_size != self.settings.embedding_dims
        ):
            raise RAGError(
                _(
                    "Database '{name}' expects {stored}-dimensional vectors, but rag.embedding_dims is {configured}.",
                    name=name,
                    stored=vector_size,
                    configured=self.settings.embedding_dims,
                )
            )

        raw_meta = info.config.metadata
        metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        warning = self._check_metadata_mismatch(metadata, name)
        return metadata, warning, vector_size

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

            try:
                metadata, warning, vector_size = self._prepare_loaded_client(new_client, name)
            except BaseException:
                new_client.close()
                raise

            previous_client = self._client
            self._client = new_client
            self._current_db = name
            self._collection_metadata = metadata
            self._collection_vector_size = vector_size
            self._model_mismatch_warning = warning
            self._manifest_cache = None
            if previous_client is not None:
                previous_client.close()

        logger.info("Loaded RAG database: %s", name)

    async def aload_database(self, name: str) -> None:
        """Load a RAG database without blocking the event loop."""
        await asyncio.to_thread(self.load_database, name)

    def unload(self) -> None:
        """Unload the current database."""
        with self._client_lock:
            client = self._client
            self._client = None
            self._current_db = None
            self._collection_metadata = {}
            self._collection_vector_size = None
            self._model_mismatch_warning = None
            self._manifest_cache = None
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

    def _scroll_points(
        self,
        client: QdrantClient,
        *,
        with_payload: list[str],
        scroll_filter: Filter | None = None,
    ) -> list[Record]:
        """Scroll through all matching points in the active collection."""
        records: list[Record] = []
        offset: Any = None
        with self._client_lock:
            self._ensure_active_client(client)
            while True:
                try:
                    batch, offset = client.scroll(
                        collection_name=self.COLLECTION_NAME,
                        scroll_filter=scroll_filter,
                        limit=_SCROLL_BATCH_SIZE,
                        offset=offset,
                        with_payload=with_payload,
                        with_vectors=False,
                    )
                except Exception as e:
                    raise RAGError(_("Failed to read points from vector database: {e}", e=e)) from e
                records.extend(batch)
                if offset is None:
                    break
        return records

    def _get_source_state(self, client: QdrantClient, source: str) -> tuple[str | None, int]:
        """Return ``(clean_file_hash, chunk_count)`` for an indexed source, or ``(None, 0)``."""
        records = self._scroll_points(
            client,
            with_payload=["file_hash", "index_sig", "total_chunks"],
            scroll_filter=build_source_filter(source),
        )
        if not records:
            return None, 0
        payloads = [rec.payload for rec in records if isinstance(rec.payload, dict)]
        if len(payloads) != len(records):
            return None, len(records)
        return resolve_clean_source_hash(payloads, self._index_signature), len(records)

    def _scan_indexed_hashes(self, client: QdrantClient) -> dict[str, str | None]:
        """Return a mapping of indexed source paths to their clean file hashes (or None if stale)."""
        records = self._scroll_points(client, with_payload=["source", "file_hash", "index_sig", "total_chunks"])
        return aggregate_indexed_hashes(records, self._index_signature)

    def _collect_sources(self, client: QdrantClient) -> list[dict[str, Any]]:
        """Aggregate sorted source file summaries with chunk counts."""
        records = self._scroll_points(client, with_payload=["source", "filename"])
        return aggregate_sources(records)

    def list_sources(self) -> list[dict[str, Any]]:
        """List all indexed source files in the active RAG database with chunk counts."""
        with self._client_lock:
            client = self._ensure_loaded()
            return self._collect_sources(client)

    async def alist_sources(self) -> list[dict[str, Any]]:
        """List all indexed source files without blocking the event loop."""
        return await asyncio.to_thread(self.list_sources)

    def remove_source(self, source_path: str) -> int:
        """Remove all indexed chunks for *source_path* from the active RAG database."""
        with self._client_lock:
            client = self._ensure_loaded()
            candidates = [source_path]
            resolved = str(_resolve_user_path(source_path))
            if resolved != source_path:
                candidates.append(resolved)

            matched_source: str | None = None
            chunk_count = 0
            for candidate in candidates:
                _existing_hash, count = self._get_source_state(client, candidate)
                if count > 0:
                    matched_source = candidate
                    chunk_count = count
                    break

            if matched_source is None:
                raise RAGError(_("Source not found in active RAG database: {source}", source=source_path))

            self._delete_source_points_sync(client, matched_source)
            self._maybe_refresh_collection_metadata(client)

        logger.info("Removed source from RAG: %s (%d chunks)", matched_source, chunk_count)
        return chunk_count

    async def aremove_source(self, source_path: str) -> int:
        """Remove all indexed chunks for *source_path* without blocking the event loop."""
        return await asyncio.to_thread(self.remove_source, source_path)

    def get_active_corpus_manifest(self, max_entries: int = 20) -> dict[str, Any] | None:
        """Return a cached summary of the active RAG database, or ``None`` if no database is loaded."""
        with self._client_lock:
            if self._client is None or self._current_db is None:
                return None
            if self._manifest_cache is None:
                self._manifest_cache = self._collect_sources(self._client)
            return format_corpus_manifest(self._current_db, self._manifest_cache, max_entries)

    async def aget_active_corpus_manifest(self, max_entries: int = 20) -> dict[str, Any] | None:
        """Return a cached active corpus summary without blocking the event loop."""
        return await asyncio.to_thread(self.get_active_corpus_manifest, max_entries)

    def get_corpus_manifest(self, max_entries: int = 20) -> dict[str, Any]:
        """Return a cached summary of the loaded RAG database's indexed sources."""
        manifest = self.get_active_corpus_manifest(max_entries)
        if manifest is None:
            raise RAGError(_("No RAG database loaded. Use /rag load <name> first."))
        return manifest

    async def aget_corpus_manifest(self, max_entries: int = 20) -> dict[str, Any]:
        """Return a cached corpus summary without blocking the event loop."""
        return await asyncio.to_thread(self.get_corpus_manifest, max_entries)

    def _upsert_points_sync(self, client: QdrantClient, points: list[PointStruct]) -> None:
        """Synchronously upsert *points* under the client lock and invalidate the manifest cache."""
        with self._client_lock:
            self._ensure_active_client(client)
            try:
                client.upsert(collection_name=self.COLLECTION_NAME, points=points)
            except Exception as e:
                raise RAGError(_("Failed to upsert points into vector database: {e}", e=e)) from e
            self._manifest_cache = None

    async def _upsert_file_points(
        self,
        client: QdrantClient,
        doc: LoadedDocument,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert points for *doc* and delete stale trailing chunks."""
        point_ids, points = build_file_points(doc, chunks, embeddings, self._index_signature)
        await asyncio.to_thread(self._upsert_points_sync, client, points)
        await self._delete_source_points(client, str(doc.path), exclude_ids=point_ids)

    async def add_file(self, file_path: str, *, force: bool = False) -> dict[str, Any]:
        """Add or incrementally update a single file in the active RAG database."""
        with self._client_lock:
            client = self._ensure_loaded()
        path = _resolve_user_path(file_path)

        if not path.exists():
            raise RAGError(_("File not found: {file_path}", file_path=file_path))
        if not path.is_file():
            raise RAGError(_("Not a file: {file_path}", file_path=file_path))

        doc = await asyncio.to_thread(load_document, path)
        source = str(path)

        if not force:
            existing_hash, existing_count = await asyncio.to_thread(self._get_source_state, client, source)
            if existing_hash == doc.file_hash:
                await asyncio.to_thread(self._maybe_refresh_collection_metadata, client)
                logger.debug("Skipped unchanged RAG file: %s (%d chunks)", path.name, existing_count)
                return {"file": source, "chunks": existing_count, "unchanged": True}

        chunks = await asyncio.to_thread(
            split_document,
            doc,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise RAGError(_("File is empty: {file_path}", file_path=file_path))

        embeddings = await self._embed_documents([(chunk, doc.path.name) for chunk in chunks])
        await self._upsert_file_points(client, doc, chunks, embeddings)
        await asyncio.to_thread(self._maybe_refresh_collection_metadata, client)

        logger.info("Added file to RAG: %s (%d chunks)", path.name, len(chunks))
        return {"file": source, "chunks": len(chunks), "unchanged": False}

    async def _flush_single_file(
        self,
        client: QdrantClient,
        doc: LoadedDocument,
        chunks: list[DocumentChunk],
        results: dict[str, Any],
    ) -> None:
        """Embed and upsert one file, isolating per-file failures."""
        try:
            embeddings = await self._embed_documents([(chunk, doc.path.name) for chunk in chunks])
            await self._upsert_file_points(client, doc, chunks, embeddings)
        except RAGError as e:
            if self._client is not client:
                raise
            logger.warning(_LOG_FAILED_INDEX, doc.path, e)
            results["failed"] += 1
            return
        results["added"] += 1
        logger.info("Added file to RAG: %s (%d chunks)", doc.path.name, len(chunks))

    async def _flush_pending_files(
        self,
        client: QdrantClient,
        pending_files: list[tuple[LoadedDocument, list[DocumentChunk]]],
        results: dict[str, Any],
    ) -> None:
        """Embed and upsert a batch of prepared files with per-file error isolation."""
        embed_items = [(chunk, doc.path.name) for doc, chunks in pending_files for chunk in chunks]
        try:
            embeddings = await self._embed_documents(embed_items)
        except RAGError as e:
            if len(pending_files) > 1 and not _is_transport_error(e) and not isinstance(e, _DimensionMismatchError):
                logger.warning(
                    "Batch embedding of %d files failed (%s); retrying each file individually",
                    len(pending_files),
                    e,
                )
                for doc, chunks in pending_files:
                    await self._flush_single_file(client, doc, chunks, results)
                return
            logger.warning("Failed to embed batch of %d files: %s", len(pending_files), e)
            results["failed"] += len(pending_files)
            return

        offset = 0
        for doc, chunks in pending_files:
            file_embeddings = embeddings[offset : offset + len(chunks)]
            offset += len(chunks)
            try:
                await self._upsert_file_points(client, doc, chunks, file_embeddings)
            except RAGError as e:
                if self._client is not client:
                    raise
                logger.warning(_LOG_FAILED_INDEX, doc.path, e)
                results["failed"] += 1
                continue
            results["added"] += 1
            logger.info("Added file to RAG from batch: %s (%d chunks)", doc.path.name, len(chunks))

    async def _prepare_directory_file(
        self,
        file_path: Path,
        existing_hashes: dict[str, str | None],
        *,
        force: bool,
        seen_sources: set[str],
        results: dict[str, Any],
    ) -> tuple[LoadedDocument, list[DocumentChunk]] | None:
        """Load, hash-check, and split one directory file, or return None if unchanged/skipped/failed."""
        source = str(file_path)
        try:
            doc = await asyncio.to_thread(load_document, file_path)
            if not force and existing_hashes.get(source) == doc.file_hash:
                results["unchanged"] += 1
                seen_sources.add(source)
                return None
            chunks = await asyncio.to_thread(
                split_document,
                doc,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        except RAGError as e:
            logger.warning(_LOG_FAILED_INDEX, file_path, e)
            results["failed"] += 1
            seen_sources.add(source)
            return None

        if not chunks:
            results["skipped"] += 1
            return None

        seen_sources.add(source)
        return (doc, chunks)

    async def _ingest_directory_files(
        self,
        client: QdrantClient,
        root: Path,
        files: list[Path],
        existing_hashes: dict[str, str | None],
        results: dict[str, Any],
        *,
        force: bool,
    ) -> set[str]:
        """Walk, batch-embed, and upsert supported files up to ``MAX_INDEXED_FILES``."""
        seen_sources: set[str] = set()
        pending_files: list[tuple[LoadedDocument, list[DocumentChunk]]] = []
        pending_chunks = 0

        for idx, file_path in enumerate(files):
            if not is_supported_rag_file(file_path):
                results["skipped"] += 1
                continue

            if results["added"] + results["unchanged"] + results["failed"] + len(pending_files) >= MAX_INDEXED_FILES:
                remaining = len(files) - idx
                results["skipped"] += remaining
                results["truncated"] = True
                logger.warning(
                    "Reached the %d file cap; skipping %d remaining files in %s",
                    MAX_INDEXED_FILES,
                    remaining,
                    root,
                )
                break

            prepared = await self._prepare_directory_file(
                file_path,
                existing_hashes,
                force=force,
                seen_sources=seen_sources,
                results=results,
            )
            if prepared is None:
                continue

            doc, chunks = prepared
            if pending_files and pending_chunks + len(chunks) > _EMBEDDING_BATCH_SIZE:
                await self._flush_pending_files(client, pending_files, results)
                pending_files = []
                pending_chunks = 0

            pending_files.append((doc, chunks))
            pending_chunks += len(chunks)

            if pending_chunks >= _EMBEDDING_BATCH_SIZE:
                await self._flush_pending_files(client, pending_files, results)
                pending_files = []
                pending_chunks = 0

        if pending_files:
            await self._flush_pending_files(client, pending_files, results)

        return seen_sources

    async def _prune_removed_sources(
        self,
        client: QdrantClient,
        root: Path,
        existing_hashes: dict[str, str | None],
        seen_sources: set[str],
    ) -> int:
        """Delete indexed points for files under *root* that no longer exist on disk."""
        pruned = 0
        for source in sorted(existing_hashes):
            if source in seen_sources or not Path(source).is_relative_to(root):
                continue
            await self._delete_source_points(client, source)
            pruned += 1
            logger.info("Pruned removed source from RAG: %s", source)
        return pruned

    async def add_directory(
        self,
        dir_path: str,
        *,
        prune: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Add or incrementally update all supported files from a directory."""
        with self._client_lock:
            client = self._ensure_loaded()
        path = _resolve_user_path(dir_path)

        if not path.exists():
            raise RAGError(_("Directory not found: {dir_path}", dir_path=dir_path))
        if not path.is_dir():
            raise RAGError(_("Not a directory: {dir_path}", dir_path=dir_path))

        existing_hashes = await asyncio.to_thread(self._scan_indexed_hashes, client)
        files = await asyncio.to_thread(walk_files, path)
        results: dict[str, Any] = {
            "added": 0,
            "unchanged": 0,
            "failed": 0,
            "skipped": 0,
            "pruned": 0,
            "truncated": False,
        }

        seen_sources = await self._ingest_directory_files(
            client,
            path,
            files,
            existing_hashes,
            results,
            force=force,
        )

        if prune and not results["truncated"]:
            results["pruned"] = await self._prune_removed_sources(client, path, existing_hashes, seen_sources)

        if not results["truncated"]:
            await asyncio.to_thread(self._maybe_refresh_collection_metadata, client)

        return results

    def _build_dense_query(self, query_embedding: list[float], fetch_k: int) -> list[float] | NearestQuery:
        """Build a plain vector query or an MMR-diversified nearest query."""
        return build_dense_query(query_embedding, fetch_k, self.settings.mmr_diversity)

    def _query_points(
        self,
        *,
        query: str,
        query_embedding: list[float] | None,
        mode: Literal["hybrid", "dense", "lexical"],
        fetch_k: int,
        query_filter: Filter | None,
    ) -> list[ScoredPoint]:
        """Execute a hybrid, dense, or lexical query against Qdrant under the client lock."""
        with self._client_lock:
            client = self._ensure_loaded()
            score_threshold = None if self.settings.score_threshold is None else float(self.settings.score_threshold)
            try:
                if mode == "hybrid" and query_embedding is not None:
                    response = client.query_points(
                        collection_name=self.COLLECTION_NAME,
                        prefetch=[
                            Prefetch(
                                query=self._build_dense_query(query_embedding, fetch_k),
                                limit=fetch_k,
                                score_threshold=score_threshold,
                            ),
                            Prefetch(query=TextQuery(text=query), using="content", limit=fetch_k),
                        ],
                        query=RrfQuery(rrf=Rrf(k=60, weights=[1.0, 1.0])),
                        query_filter=query_filter,
                        limit=fetch_k,
                        with_payload=True,
                    )
                elif mode == "dense" and query_embedding is not None:
                    response = client.query_points(
                        collection_name=self.COLLECTION_NAME,
                        query=self._build_dense_query(query_embedding, fetch_k),
                        query_filter=query_filter,
                        limit=fetch_k,
                        with_payload=True,
                        score_threshold=score_threshold,
                    )
                else:
                    response = client.query_points(
                        collection_name=self.COLLECTION_NAME,
                        query=TextQuery(text=query),
                        using="content",
                        query_filter=query_filter,
                        limit=fetch_k,
                        with_payload=True,
                    )
            except Exception as e:
                raise RAGError(_("Failed to query vector database: {e}", e=e)) from e
            return response.points

    def _retrieve_points(self, point_ids: list[str]) -> list[Record]:
        """Retrieve points by deterministic ID under the client lock."""
        with self._client_lock:
            client = self._ensure_loaded()
            try:
                return client.retrieve(
                    collection_name=self.COLLECTION_NAME,
                    ids=point_ids,
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception as e:
                raise RAGError(_("Failed to retrieve points from vector database: {e}", e=e)) from e

    async def _expand_hits_with_neighbors(
        self,
        selected: list[tuple[ScoredPoint, dict[str, Any]]],
        results: list[dict[str, Any]],
        window: int,
    ) -> None:
        """Fetch neighboring chunks in a single batch retrieve and merge them into *results*."""
        spans = [neighbor_span(payload, window) for _hit, payload in selected]
        neighbor_ids = collect_neighbor_ids(spans)
        if not neighbor_ids:
            return
        records = await asyncio.to_thread(self._retrieve_points, neighbor_ids)
        neighbors_by_id = {str(rec.id): rec.payload for rec in records if isinstance(rec.payload, dict)}
        max_overlap = self.settings.chunk_overlap + 64
        for result, (_hit, payload), span in zip(results, selected, spans, strict=True):
            if span is not None:
                merge_neighbors(result, payload, span, neighbors_by_id, max_overlap=max_overlap)

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        filename: str | None = None,
        extensions: Sequence[str] | None = None,
        path_prefix: str | None = None,
        retrieval_mode: Literal["hybrid", "dense", "lexical"] | None = None,
        expand_neighbors: bool = False,
    ) -> list[dict[str, Any]]:
        """Search the active RAG database using hybrid, dense, or lexical retrieval."""
        if not query.strip():
            raise RAGError(_("Search query cannot be empty."))
        limit = self.settings.default_top_k if top_k is None else top_k
        if limit <= 0:
            raise RAGError(_("Limit must be greater than 0"))

        with self._client_lock:
            self._ensure_loaded()
            pushdown_supported = self._supports_prefix_pushdown()

        mode = retrieval_mode or self.settings.retrieval_mode
        norm_prefix = normalize_path_prefix(path_prefix) if path_prefix and path_prefix.strip() else None
        pushdown_prefix = norm_prefix if pushdown_supported else None
        query_embedding = await self._embed_query(query) if mode in ("hybrid", "dense") else None
        query_filter = build_search_filter(filename, extensions, pushdown_prefix)
        fetch_k = max(limit * 4, 20)
        if norm_prefix is not None and pushdown_prefix is None:
            fetch_k = max(fetch_k * 2, 50)

        points = await asyncio.to_thread(
            self._query_points,
            query=query,
            query_embedding=query_embedding,
            mode=mode,
            fetch_k=fetch_k,
            query_filter=query_filter,
        )

        selected = select_hits(
            points,
            limit,
            max_per_source=self.settings.max_chunks_per_source,
            norm_prefix=norm_prefix,
        )
        results = [format_hit(hit, payload) for hit, payload in selected]

        window = max(1, self.settings.neighbor_window) if expand_neighbors else self.settings.neighbor_window
        if window > 0 and results:
            await self._expand_hits_with_neighbors(selected, results, window)

        return results

    async def _embed_documents(self, items: Sequence[tuple[DocumentChunk, str]]) -> list[list[float]]:
        """Format document chunks with model prefixes and generate embeddings."""
        texts = [
            format_document_text(
                chunk.content,
                f"{filename} ({chunk.section})" if chunk.section else filename,
                self._prefixes,
            )
            for chunk, filename in items
        ]
        return await self._embed_texts(texts)

    async def _embed_query(self, query: str) -> list[float]:
        """Format a search query with model prefixes and generate its embedding."""
        formatted = format_query_text(query, self._prefixes)
        return (await self._embed_texts([formatted]))[0]

    def _validate_embed_batch(
        self,
        embeddings: list[list[float]],
        expected_count: int,
        expected_dim: int | None,
        offset: int,
    ) -> int:
        """Validate a batch of embedding vectors and return the expected dimensionality."""
        if len(embeddings) != expected_count:
            validate_embeddings_batch(embeddings, expected_count, 0, offset)

        collection_size = self._collection_vector_size
        if collection_size is not None:
            if len(embeddings[0]) != collection_size:
                raise _DimensionMismatchError(
                    _(
                        "Database '{name}' expects {stored}-dimensional vectors, "
                        "but model '{model}' produces {actual}-dimensional vectors.",
                        name=self._current_db or "",
                        stored=collection_size,
                        model=self.settings.embedder_model,
                        actual=len(embeddings[0]),
                    )
                )
            resolved_dim = collection_size
        elif expected_dim is None:
            if not embeddings[0]:
                raise RAGError(_(_DETECT_DIMS_ERR_MSG, model=self.settings.embedder_model))
            resolved_dim = len(embeddings[0])
        else:
            resolved_dim = expected_dim

        validate_embeddings_batch(embeddings, expected_count, resolved_dim, offset)
        return resolved_dim

    async def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate and validate embeddings for *texts* in batches using Ollama."""
        if not texts:
            return []
        request_dims = self._request_dimensions
        expected_dim: int | None = request_dims
        all_embeddings: list[list[float]] = []

        for offset in range(0, len(texts), _EMBEDDING_BATCH_SIZE):
            batch_texts = texts[offset : offset + _EMBEDDING_BATCH_SIZE]
            try:
                response = await self._embedder().embed(
                    model=self.settings.embedder_model,
                    input=batch_texts,
                    dimensions=request_dims,
                )
            except Exception as e:
                raise RAGError(_(_EMBED_ERR_MSG, e=e)) from e

            embeddings: list[list[float]] = [list(vec) for vec in response.embeddings]
            expected_dim = self._validate_embed_batch(embeddings, len(batch_texts), expected_dim, offset)
            all_embeddings.extend(embeddings)

        return all_embeddings

    def _delete_source_points_sync(
        self,
        client: QdrantClient,
        source: str,
        exclude_ids: Sequence[str] = (),
    ) -> None:
        """Synchronously delete points for *source*, optionally preserving *exclude_ids*."""
        filt = build_source_filter(source, exclude_ids=exclude_ids)
        with self._client_lock:
            self._ensure_active_client(client)
            try:
                client.delete(
                    collection_name=self.COLLECTION_NAME,
                    points_selector=filt,
                    wait=True,
                )
            except Exception as e:
                raise RAGError(
                    _("Failed to delete existing points for source '{source}': {e}", source=source, e=e)
                ) from e
            self._manifest_cache = None

    async def _delete_source_points(
        self,
        client: QdrantClient,
        source: str,
        exclude_ids: Sequence[str] = (),
    ) -> None:
        """Delete points previously indexed for a given source path, keeping *exclude_ids*."""
        await asyncio.to_thread(self._delete_source_points_sync, client, source, exclude_ids)


__all__ = [
    "MAX_INDEXED_FILES",
    "MAX_RAG_FILE_SIZE",
    "SUPPORTED_RAG_EXTENSIONS",
    "SUPPORTED_RAG_FILENAMES",
    "RAGError",
    "RAGManager",
]
