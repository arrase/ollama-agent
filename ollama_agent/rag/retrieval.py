"""Pure Qdrant payload, filter, query, selection, and neighbor-expansion helpers for RAG."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, TypeGuard

from qdrant_client.models import (
    Condition,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchValue,
    Mmr,
    NearestQuery,
    PointStruct,
    Record,
    ScoredPoint,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
)

from ..i18n import _
from .documents import DocumentChunk, LoadedDocument
from .errors import RAGError

_MMR_CANDIDATES_LIMIT_MAX = 16_384
_REQUIRED_PAYLOAD_KEYS: frozenset[str] = frozenset({"content", "filename", "source"})
_OPTIONAL_HIT_KEYS: tuple[str, ...] = (
    "chunk_index",
    "total_chunks",
    "start_line",
    "end_line",
    "section",
    "page",
    "ext",
)
TEXT_INDEX_SCHEMA = TextIndexParams(
    type=TextIndexType.TEXT,
    tokenizer=TokenizerType.WORD,
    lowercase=True,
    scoring=True,
)


def is_int(value: object) -> TypeGuard[int]:
    """Return whether *value* is a plain ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def generate_point_id(source: str, chunk_index: int) -> str:
    """Generate a unique point ID as a UUID string from source and chunk index."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{chunk_index}"))


def compute_source_prefixes(source: str) -> list[str]:
    """Return normalized POSIX ancestor path prefixes for *source* (supporting Windows drives)."""
    parts = PurePosixPath(source.replace("\\", "/")).parts
    if not parts:
        return []
    return [str(PurePosixPath(*parts[:idx])) for idx in range(1, len(parts) + 1)]


def normalize_path_prefix(path_prefix: str) -> str:
    """Expand ``~``, normalize separators to ``/``, and strip trailing slashes (except root ``/``)."""
    try:
        expanded = str(Path(path_prefix).expanduser())
    except (RuntimeError, OSError, ValueError) as e:
        raise RAGError(_("Invalid path '{path}': {e}", path=path_prefix, e=e)) from e
    norm = str(PurePosixPath(expanded.replace("\\", "/")))
    return "/" if norm == "//" else norm


def matches_path_prefix(source: str, norm_prefix: str) -> bool:
    """Check whether *source* lies within *norm_prefix* at an exact path-segment boundary."""
    norm_source = str(PurePosixPath(source.replace("\\", "/")))
    if norm_prefix == "/":
        return norm_source.startswith("/")
    return norm_source == norm_prefix or norm_source.startswith(f"{norm_prefix}/")


def resolve_clean_source_hash(payloads: Sequence[dict[str, Any]], expected_sig: str) -> str | None:
    """Return the uniform file hash if every chunk payload matches *expected_sig* and chunk count."""
    if not payloads:
        return None
    count = len(payloads)
    expected_hash: str | None = None
    for payload in payloads:
        file_hash = payload.get("file_hash")
        if not isinstance(file_hash, str) or not file_hash:
            return None
        if payload.get("index_sig") != expected_sig:
            return None
        total_chunks = payload.get("total_chunks")
        if total_chunks is not None and (not is_int(total_chunks) or total_chunks != count):
            return None
        if expected_hash is None:
            expected_hash = file_hash
        elif file_hash != expected_hash:
            return None
    return expected_hash


def build_point_payload(doc: LoadedDocument, chunk: DocumentChunk, index_sig: str) -> dict[str, Any]:
    """Construct the Qdrant payload dictionary for a document chunk."""
    source = str(doc.path)
    payload: dict[str, Any] = {
        "content": chunk.content,
        "source": source,
        "source_prefixes": compute_source_prefixes(source),
        "filename": doc.path.name,
        "ext": doc.ext,
        "chunk_index": chunk.chunk_index,
        "total_chunks": chunk.total_chunks,
        "start_index": chunk.start_index,
        "file_hash": doc.file_hash,
        "index_sig": index_sig,
    }
    if chunk.start_line is not None:
        payload["start_line"] = chunk.start_line
    if chunk.end_line is not None:
        payload["end_line"] = chunk.end_line
    if chunk.section is not None:
        payload["section"] = chunk.section
    if chunk.page is not None:
        payload["page"] = chunk.page
    return payload


def build_file_points(
    doc: LoadedDocument,
    chunks: Sequence[DocumentChunk],
    embeddings: Sequence[list[float]],
    index_sig: str,
) -> tuple[list[str], list[PointStruct]]:
    """Build deterministic point IDs and Qdrant ``PointStruct`` objects for *doc*."""
    source = str(doc.path)
    point_ids = [generate_point_id(source, chunk.chunk_index) for chunk in chunks]
    points = [
        PointStruct(
            id=point_id,
            vector=embedding,
            payload=build_point_payload(doc, chunk, index_sig),
        )
        for point_id, chunk, embedding in zip(point_ids, chunks, embeddings, strict=True)
    ]
    return point_ids, points


def build_source_filter(source: str, exclude_ids: Sequence[str] = ()) -> Filter:
    """Build a Qdrant filter targeting *source*, optionally excluding specific point IDs."""
    return Filter(
        must=[FieldCondition(key="source", match=MatchValue(value=source))],
        must_not=[HasIdCondition(has_id=list(exclude_ids))] if exclude_ids else None,
    )


def aggregate_indexed_hashes(records: Sequence[Record], expected_sig: str) -> dict[str, str | None]:
    """Map each indexed source path in *records* to its clean file hash (or ``None`` if stale)."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        payload = record.payload
        if not isinstance(payload, dict):
            continue
        source = payload.get("source")
        if not isinstance(source, str):
            continue
        by_source.setdefault(source, []).append(payload)
    return {source: resolve_clean_source_hash(payloads, expected_sig) for source, payloads in by_source.items()}


def aggregate_sources(records: Sequence[Record]) -> list[dict[str, Any]]:
    """Aggregate sorted source file summaries with chunk counts from scrolled records."""
    by_source: dict[str, dict[str, Any]] = {}
    for record in records:
        payload = record.payload
        if not isinstance(payload, dict):
            continue
        source = payload.get("source")
        if not isinstance(source, str):
            continue
        entry = by_source.get(source)
        if entry is None:
            raw_filename = payload.get("filename")
            filename = raw_filename if isinstance(raw_filename, str) else Path(source).name
            by_source[source] = {"source": source, "filename": filename, "chunks": 1}
        else:
            entry["chunks"] += 1
    return [by_source[src] for src in sorted(by_source)]


def format_corpus_manifest(
    db_name: str,
    sources: list[dict[str, Any]],
    max_entries: int,
) -> dict[str, Any]:
    """Build a corpus manifest dictionary summarizing indexed sources."""
    total_chunks = sum(entry["chunks"] for entry in sources)
    return {
        "database": db_name,
        "total_chunks": total_chunks,
        "total_files": len(sources),
        "sources": [entry["source"] for entry in sources[:max_entries]],
        "truncated": len(sources) > max_entries,
    }


def build_search_filter(
    filename: str | None,
    extensions: Sequence[str] | None,
    path_prefix: str | None = None,
) -> Filter | None:
    """Build a Qdrant payload filter for filename, extension, and optional path-prefix constraints."""
    conditions: list[Condition] = []
    if filename:
        conditions.append(FieldCondition(key="filename", match=MatchValue(value=filename)))
    if extensions:
        normalized = [ext if ext.startswith(".") else f".{ext}" for raw in extensions if (ext := raw.strip().lower())]
        if normalized:
            conditions.append(FieldCondition(key="ext", match=MatchAny(any=normalized)))
    if path_prefix is not None:
        conditions.append(FieldCondition(key="source_prefixes", match=MatchValue(value=path_prefix)))
    return Filter(must=conditions) if conditions else None


def build_dense_query(
    query_embedding: list[float],
    fetch_k: int,
    mmr_diversity: float | None,
) -> list[float] | NearestQuery:
    """Build a plain vector query or an MMR-diversified nearest query."""
    if mmr_diversity is not None:
        return NearestQuery(
            nearest=query_embedding,
            mmr=Mmr(
                diversity=float(mmr_diversity),
                candidates_limit=min(fetch_k, _MMR_CANDIDATES_LIMIT_MAX),
            ),
        )
    return query_embedding


def validate_hit_payload(hit: ScoredPoint) -> dict[str, Any]:
    """Validate required payload fields on a Qdrant search hit."""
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
    return payload


def format_hit(hit: ScoredPoint, payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a validated Qdrant hit into a search result dictionary."""
    result: dict[str, Any] = {
        "content": payload["content"],
        "filename": payload["filename"],
        "source": payload["source"],
        "score": float(hit.score),
    }
    for key in _OPTIONAL_HIT_KEYS:
        if key in payload and payload[key] is not None:
            result[key] = payload[key]
    return result


def select_hits(
    points: Sequence[ScoredPoint],
    limit: int,
    *,
    max_per_source: int,
    norm_prefix: str | None = None,
) -> list[tuple[ScoredPoint, dict[str, Any]]]:
    """Validate payloads, apply optional path prefix filtering, and cap chunks per source."""
    per_source_counts: dict[str, int] = {}
    selected: list[tuple[ScoredPoint, dict[str, Any]]] = []

    for hit in points:
        payload = validate_hit_payload(hit)
        source = str(payload["source"])
        if norm_prefix is not None and not matches_path_prefix(source, norm_prefix):
            continue
        count = per_source_counts.get(source, 0)
        if count >= max_per_source:
            continue
        per_source_counts[source] = count + 1
        selected.append((hit, payload))
        if len(selected) == limit:
            break
    return selected


def validate_embeddings_batch(
    embeddings: list[list[float]],
    expected_count: int,
    expected_dim: int,
    offset: int,
) -> None:
    """Verify embedding vector count and exact dimensionality for a batch."""
    if len(embeddings) != expected_count:
        raise RAGError(
            _(
                "Embedding generation returned {actual} vectors for {expected} inputs",
                actual=len(embeddings),
                expected=expected_count,
            )
        )
    for idx, vec in enumerate(embeddings):
        if len(vec) != expected_dim:
            raise RAGError(
                _(
                    "Embedding dimension mismatch for text {idx}: got {actual}, expected {expected}",
                    idx=offset + idx,
                    actual=len(vec),
                    expected=expected_dim,
                )
            )


def neighbor_span(payload: dict[str, Any], window: int) -> tuple[str, int, int, int] | None:
    """Return ``(source, chunk_index, start_idx, end_idx)`` if *payload* has neighbor chunks."""
    chunk_index = payload.get("chunk_index")
    total_chunks = payload.get("total_chunks")
    if not (is_int(chunk_index) and is_int(total_chunks)):
        return None
    if not (0 <= chunk_index < total_chunks):
        return None
    start_idx = max(0, chunk_index - window)
    end_idx = min(total_chunks - 1, chunk_index + window)
    if start_idx == end_idx:
        return None
    return (str(payload["source"]), chunk_index, start_idx, end_idx)


def collect_neighbor_ids(spans: Sequence[tuple[str, int, int, int] | None]) -> list[str]:
    """Collect deduplicated deterministic point IDs for all non-self neighbor slots in *spans*."""
    return list(
        dict.fromkeys(
            generate_point_id(span[0], idx)
            for span in spans
            if span is not None
            for idx in range(span[2], span[3] + 1)
            if idx != span[1]
        )
    )


def _expanded_line_span(ordered: list[dict[str, Any]]) -> tuple[int | None, int | None]:
    """Compute merged ``(start_line, end_line)`` across ordered chunk payloads."""
    start_lines = [line for item in ordered if is_int(line := item.get("start_line"))]
    end_lines = [line for item in ordered if is_int(line := item.get("end_line"))]
    return (min(start_lines) if start_lines else None, max(end_lines) if end_lines else None)


def _expanded_page_span(ordered: list[dict[str, Any]]) -> tuple[int | None, int | None]:
    """Compute merged ``(min_page, max_page)`` across ordered chunk payloads."""
    pages = [page for item in ordered if is_int(page := item.get("page"))]
    return (min(pages), max(pages)) if pages else (None, None)


def join_overlapping_chunks(chunks: Sequence[str], max_overlap: int) -> str:
    """Join consecutive chunk texts, deduplicating overlapping suffix/prefix spans."""
    if not chunks:
        return ""
    merged = chunks[0]
    for next_text in chunks[1:]:
        overlap_limit = min(len(merged), len(next_text), max_overlap)
        overlap = 0
        for k in range(overlap_limit, 0, -1):
            if merged.endswith(next_text[:k]):
                overlap = k
                break
        merged = f"{merged}{next_text[overlap:]}" if overlap > 0 else f"{merged}\n{next_text}"
    return merged


def merge_neighbors(
    result: dict[str, Any],
    payload: dict[str, Any],
    span: tuple[str, int, int, int],
    neighbors_by_id: dict[str, dict[str, Any]],
    *,
    max_overlap: int,
) -> None:
    """Merge retrieved neighboring chunks into *result* in chunk order."""
    source, chunk_index, start_idx, end_idx = span
    ordered_with_idx: list[tuple[int, dict[str, Any]]] = []
    merged_any = False
    for idx in range(start_idx, end_idx + 1):
        if idx == chunk_index:
            ordered_with_idx.append((idx, payload))
            continue
        neighbor = neighbors_by_id.get(generate_point_id(source, idx))
        if neighbor is not None and isinstance(neighbor.get("content"), str):
            ordered_with_idx.append((idx, neighbor))
            merged_any = True
    if not merged_any:
        return

    ordered = [item for _, item in ordered_with_idx]
    result["content"] = join_overlapping_chunks([str(item["content"]) for item in ordered], max_overlap)
    result["chunk_start"] = ordered_with_idx[0][0]
    result["chunk_end"] = ordered_with_idx[-1][0]
    start_line, end_line = _expanded_line_span(ordered)
    if start_line is not None:
        result["start_line"] = start_line
    if end_line is not None:
        result["end_line"] = end_line
    min_page, max_page = _expanded_page_span(ordered)
    if min_page is not None:
        result["page"] = min_page
        if max_page is not None and max_page > min_page:
            result["page_end"] = max_page
    result["expanded"] = True


__all__ = [
    "TEXT_INDEX_SCHEMA",
    "aggregate_indexed_hashes",
    "aggregate_sources",
    "build_dense_query",
    "build_file_points",
    "build_point_payload",
    "build_search_filter",
    "build_source_filter",
    "collect_neighbor_ids",
    "compute_source_prefixes",
    "format_corpus_manifest",
    "format_hit",
    "generate_point_id",
    "is_int",
    "join_overlapping_chunks",
    "matches_path_prefix",
    "merge_neighbors",
    "neighbor_span",
    "normalize_path_prefix",
    "resolve_clean_source_hash",
    "select_hits",
    "validate_embeddings_batch",
    "validate_hit_payload",
]
