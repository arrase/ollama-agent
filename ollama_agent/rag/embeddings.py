"""Embedding prefix templates and dimension resolution for RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ..core.models import (
    ModelCapabilityError,
    extract_embedding_length,
    fetch_model_show_info,
)
from ..i18n import _
from .errors import RAGError

_TEXT_PLACEHOLDER = "{text}"
_DOCUMENT_PLACEHOLDER_RE = re.compile(r"\{(?:title|text)\}")


@dataclass(frozen=True, slots=True)
class EmbeddingPrefixes:
    """Query and document formatting templates for an embedding model."""

    query_template: str
    document_template: str


@dataclass(frozen=True, slots=True)
class ResolvedEmbeddingSpec:
    """Resolved embedding vector dimensions and optional Matryoshka request truncation."""

    effective_dims: int
    native_dims: int | None
    request_dimensions: int | None


_DEFAULT_PREFIXES = EmbeddingPrefixes(
    query_template=_TEXT_PLACEHOLDER,
    document_template=_TEXT_PLACEHOLDER,
)
_EMBEDDINGGEMMA_PREFIXES = EmbeddingPrefixes(
    query_template="task: search result | query: {text}",
    document_template="title: {title} | text: {text}",
)
_NOMIC_PREFIXES = EmbeddingPrefixes(
    query_template="search_query: {text}",
    document_template="search_document: {text}",
)
_RETRIEVAL_INSTRUCTION_PREFIXES = EmbeddingPrefixes(
    query_template="Represent this sentence for searching relevant passages: {text}",
    document_template=_TEXT_PLACEHOLDER,
)
_E5_PREFIXES = EmbeddingPrefixes(
    query_template="query: {text}",
    document_template="passage: {text}",
)
_QWEN3_PREFIXES = EmbeddingPrefixes(
    query_template=(
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: {text}"
    ),
    document_template=_TEXT_PLACEHOLDER,
)

_PREFIX_PRESETS: tuple[tuple[tuple[str, ...], EmbeddingPrefixes], ...] = (
    (("embeddinggemma",), _EMBEDDINGGEMMA_PREFIXES),
    (("nomic-embed",), _NOMIC_PREFIXES),
    (("mxbai-embed", "snowflake-arctic-embed"), _RETRIEVAL_INSTRUCTION_PREFIXES),
    (("e5", "multilingual-e5"), _E5_PREFIXES),
    (("qwen3-embedding",), _QWEN3_PREFIXES),
)


def _normalize_model_name(model: str) -> str:
    """Strip optional registry path prefix and tag, then lowercase."""
    base = model.strip().rsplit("/", 1)[-1]
    return base.split(":", 1)[0].lower()


def _preset_for_model(model: str) -> EmbeddingPrefixes:
    normalized = _normalize_model_name(model)
    for prefixes, preset in _PREFIX_PRESETS:
        if normalized.startswith(prefixes):
            return preset
    if "-e5-" in normalized:
        return _E5_PREFIXES
    return _DEFAULT_PREFIXES


def _override_template(override: str, fallback: str) -> str:
    if not override:
        return fallback
    return override if _TEXT_PLACEHOLDER in override else f"{override}{_TEXT_PLACEHOLDER}"


def resolve_embedding_prefixes(
    model: str,
    *,
    query_prefix: str = "",
    document_prefix: str = "",
) -> EmbeddingPrefixes:
    """Resolve query and document prefix templates for an embedding model."""
    preset = _preset_for_model(model)
    return EmbeddingPrefixes(
        query_template=_override_template(query_prefix, preset.query_template),
        document_template=_override_template(document_prefix, preset.document_template),
    )


def format_query_text(query: str, prefixes: EmbeddingPrefixes) -> str:
    """Format a query string using the configured query template without brace interpolation errors."""
    return prefixes.query_template.replace(_TEXT_PLACEHOLDER, query)


def format_document_text(content: str, title: str, prefixes: EmbeddingPrefixes) -> str:
    """Format a document chunk using the configured document template without brace interpolation errors."""
    values = {"{title}": title, _TEXT_PLACEHOLDER: content}
    return _DOCUMENT_PLACEHOLDER_RE.sub(lambda match: values[match.group(0)], prefixes.document_template)


async def resolve_embedding_spec(
    model: str,
    base_url: str,
    configured_dims: int | Literal["auto"],
) -> ResolvedEmbeddingSpec:
    """Resolve effective embedding dimensions and optional Matryoshka truncation for a model."""
    try:
        info = await fetch_model_show_info(model, base_url)
    except ModelCapabilityError as exc:
        raise RAGError(str(exc)) from exc

    native_dims = extract_embedding_length(info.modelinfo) if isinstance(info.modelinfo, dict) else None

    if configured_dims == "auto":
        if native_dims is None:
            raise RAGError(
                _(
                    "Could not detect embedding dimensions for model '{model}'. Set rag.embedding_dims explicitly.",
                    model=model,
                )
            )
        return ResolvedEmbeddingSpec(
            effective_dims=native_dims,
            native_dims=native_dims,
            request_dimensions=None,
        )

    if native_dims is not None and configured_dims > native_dims:
        raise RAGError(
            _(
                "Configured embedding_dims ({configured}) exceeds native dimensions ({native}) for model '{model}'.",
                configured=configured_dims,
                native=native_dims,
                model=model,
            )
        )

    request_dimensions = configured_dims if native_dims is not None and configured_dims < native_dims else None
    return ResolvedEmbeddingSpec(
        effective_dims=configured_dims,
        native_dims=native_dims,
        request_dimensions=request_dimensions,
    )


__all__ = [
    "EmbeddingPrefixes",
    "ResolvedEmbeddingSpec",
    "format_document_text",
    "format_query_text",
    "resolve_embedding_prefixes",
    "resolve_embedding_spec",
]
