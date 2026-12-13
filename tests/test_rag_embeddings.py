from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from ollama_agent.rag.embeddings import (
    EmbeddingPrefixes,
    format_document_text,
    format_query_text,
    resolve_embedding_prefixes,
)

_DEFAULT_EXPECTED = EmbeddingPrefixes(
    query_template="{text}",
    document_template="{text}",
)


def test_embedding_prefixes_is_frozen_with_slots() -> None:
    prefixes = EmbeddingPrefixes(query_template="q: {text}", document_template="d: {text}")

    assert hasattr(EmbeddingPrefixes, "__slots__")
    with pytest.raises(FrozenInstanceError):
        prefixes.query_template = "other"  # type: ignore[misc]


def test_resolve_embedding_prefixes_defaults_to_raw_text() -> None:
    assert resolve_embedding_prefixes() == _DEFAULT_EXPECTED
    assert resolve_embedding_prefixes("", "") == _DEFAULT_EXPECTED
    assert resolve_embedding_prefixes(query_prefix="", document_prefix="") == _DEFAULT_EXPECTED


def test_resolve_embedding_prefixes_plain_prefixes() -> None:
    assert resolve_embedding_prefixes(query_prefix="Q: ") == EmbeddingPrefixes(
        query_template="Q: {text}",
        document_template="{text}",
    )
    assert resolve_embedding_prefixes(document_prefix="DOC: ") == EmbeddingPrefixes(
        query_template="{text}",
        document_template="DOC: {text}",
    )
    assert resolve_embedding_prefixes("search_query: ", "search_document: ") == EmbeddingPrefixes(
        query_template="search_query: {text}",
        document_template="search_document: {text}",
    )


def test_resolve_embedding_prefixes_explicit_templates() -> None:
    resolved = resolve_embedding_prefixes(
        query_prefix="task: search result | query: {text}",
        document_prefix="title: {title} | text: {text}",
    )
    assert resolved == EmbeddingPrefixes(
        query_template="task: search result | query: {text}",
        document_template="title: {title} | text: {text}",
    )

    custom_wrapped = resolve_embedding_prefixes(
        query_prefix="search({text})",
        document_prefix="[{title}] -> {text}",
    )
    assert custom_wrapped == EmbeddingPrefixes(
        query_template="search({text})",
        document_template="[{title}] -> {text}",
    )

    # A template containing {title} without {text} still appends {text}.
    title_only_prefix = resolve_embedding_prefixes(document_prefix="[{title}] ")
    assert title_only_prefix == EmbeddingPrefixes(
        query_template="{text}",
        document_template="[{title}] {text}",
    )

    explicit_raw = resolve_embedding_prefixes(query_prefix="{text}", document_prefix="{text}")
    assert explicit_raw == _DEFAULT_EXPECTED


def test_format_query_text_preserves_braces_in_code_and_json() -> None:
    raw_query = 'How does f"{user}: {{key}}" and {"a": {1, 2}} work with {text}?'

    default_prefixes = resolve_embedding_prefixes()
    assert format_query_text(raw_query, default_prefixes) == raw_query

    custom_prefixes = resolve_embedding_prefixes(query_prefix="task: search result | query: {text}")
    assert format_query_text(raw_query, custom_prefixes) == f"task: search result | query: {raw_query}"


def test_format_document_text_preserves_braces_and_avoids_cross_substitution() -> None:
    code_chunk = 'data = {"title": "{title}", "text": "{text}", "fmt": f"{value:02d}"}'
    prefixes = resolve_embedding_prefixes(document_prefix="title: {title} | text: {text}")

    formatted = format_document_text(code_chunk, "rag/embeddings.py", prefixes)
    assert formatted == f"title: rag/embeddings.py | text: {code_chunk}"

    # A filename containing literal "{text}" must not be substituted with the document body.
    tricky_title = "template_{text}.py"
    formatted_tricky = format_document_text(code_chunk, tricky_title, prefixes)
    assert formatted_tricky == f"title: {tricky_title} | text: {code_chunk}"

    # Reversed placeholder order in a custom template must also avoid cross-substitution.
    reversed_prefixes = resolve_embedding_prefixes(document_prefix="{text} (source: {title})")
    assert format_document_text(code_chunk, tricky_title, reversed_prefixes) == f"{code_chunk} (source: {tricky_title})"


def test_format_document_text_without_title_placeholder() -> None:
    json_chunk = '{"items": [1, 2], "meta": {"ok": true}}'

    assert format_document_text(json_chunk, "payload.json", resolve_embedding_prefixes()) == json_chunk

    prefixed = resolve_embedding_prefixes(document_prefix="search_document: ")
    assert format_document_text(json_chunk, "payload.json", prefixed) == f"search_document: {json_chunk}"
