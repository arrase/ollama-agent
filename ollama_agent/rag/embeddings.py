"""Embedding prefix templates for RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TEXT_PLACEHOLDER = "{text}"
_DOCUMENT_PLACEHOLDER_RE = re.compile(r"\{(?:title|text)\}")


@dataclass(frozen=True, slots=True)
class EmbeddingPrefixes:
    """Query and document formatting templates for an embedding model."""

    query_template: str
    document_template: str


def _resolve_template(prefix: str) -> str:
    if not prefix:
        return _TEXT_PLACEHOLDER
    return prefix if _TEXT_PLACEHOLDER in prefix else f"{prefix}{_TEXT_PLACEHOLDER}"


def resolve_embedding_prefixes(
    query_prefix: str = "",
    document_prefix: str = "",
) -> EmbeddingPrefixes:
    """Resolve query and document prefix templates from configured prefix strings."""
    return EmbeddingPrefixes(
        query_template=_resolve_template(query_prefix),
        document_template=_resolve_template(document_prefix),
    )


def format_query_text(query: str, prefixes: EmbeddingPrefixes) -> str:
    """Format a query string using the configured query template without brace interpolation errors."""
    return prefixes.query_template.replace(_TEXT_PLACEHOLDER, query)


def format_document_text(content: str, title: str, prefixes: EmbeddingPrefixes) -> str:
    """Format a document chunk using the configured document template without brace interpolation errors."""
    values = {"{title}": title, _TEXT_PLACEHOLDER: content}
    return _DOCUMENT_PLACEHOLDER_RE.sub(lambda match: values[match.group(0)], prefixes.document_template)


__all__ = [
    "EmbeddingPrefixes",
    "format_document_text",
    "format_query_text",
    "resolve_embedding_prefixes",
]
