from __future__ import annotations

import re
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import AsyncMock, patch

import pytest

from ollama_agent.core.models import ExtendedShowResponse, ModelCapabilityError
from ollama_agent.rag.embeddings import (
    EmbeddingPrefixes,
    ResolvedEmbeddingSpec,
    format_document_text,
    format_query_text,
    resolve_embedding_prefixes,
    resolve_embedding_spec,
)
from ollama_agent.rag.errors import RAGError

_EMBEDDINGGEMMA_EXPECTED = EmbeddingPrefixes(
    query_template="task: search result | query: {text}",
    document_template="title: {title} | text: {text}",
)
_NOMIC_EXPECTED = EmbeddingPrefixes(
    query_template="search_query: {text}",
    document_template="search_document: {text}",
)
_RETRIEVAL_EXPECTED = EmbeddingPrefixes(
    query_template="Represent this sentence for searching relevant passages: {text}",
    document_template="{text}",
)
_E5_EXPECTED = EmbeddingPrefixes(
    query_template="query: {text}",
    document_template="passage: {text}",
)
_QWEN3_EXPECTED = EmbeddingPrefixes(
    query_template=(
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: {text}"
    ),
    document_template="{text}",
)
_DEFAULT_EXPECTED = EmbeddingPrefixes(
    query_template="{text}",
    document_template="{text}",
)


def test_dataclasses_are_frozen_with_slots() -> None:
    prefixes = EmbeddingPrefixes(query_template="q: {text}", document_template="d: {text}")
    spec = ResolvedEmbeddingSpec(effective_dims=256, native_dims=768, request_dimensions=256)

    assert hasattr(EmbeddingPrefixes, "__slots__")
    assert hasattr(ResolvedEmbeddingSpec, "__slots__")

    with pytest.raises(FrozenInstanceError):
        prefixes.query_template = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        spec.effective_dims = 512  # type: ignore[misc]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # embeddinggemma family
        ("embeddinggemma", _EMBEDDINGGEMMA_EXPECTED),
        ("embeddinggemma-2:740m", _EMBEDDINGGEMMA_EXPECTED),
        ("hf.co/google/EmbeddingGemma-300M-QAT:Q8_0", _EMBEDDINGGEMMA_EXPECTED),
        ("registry.local:5000/org/EMBEDDINGGEMMA:latest", _EMBEDDINGGEMMA_EXPECTED),
        # nomic-embed family
        ("nomic-embed-text", _NOMIC_EXPECTED),
        ("nomic-embed-text:v1.5", _NOMIC_EXPECTED),
        ("hf.co/nomic-ai/NOMIC-EMBED-TEXT-V2-MOE:latest", _NOMIC_EXPECTED),
        # mxbai-embed family
        ("mxbai-embed-large", _RETRIEVAL_EXPECTED),
        ("mxbai-embed-large:335m", _RETRIEVAL_EXPECTED),
        ("registry.example.com:5000/mixedbread-ai/MXBAI-EMBED-XSMALL-V1:q8_0", _RETRIEVAL_EXPECTED),
        # snowflake-arctic-embed family
        ("snowflake-arctic-embed", _RETRIEVAL_EXPECTED),
        ("snowflake-arctic-embed2:568m", _RETRIEVAL_EXPECTED),
        ("hf.co/Snowflake/Snowflake-Arctic-Embed-L-v2.0:latest", _RETRIEVAL_EXPECTED),
        # e5 family
        ("e5-large-v2", _E5_EXPECTED),
        ("E5-SMALL:latest", _E5_EXPECTED),
        ("multilingual-e5-large:f16", _E5_EXPECTED),
        ("hf.co/intfloat/Multilingual-E5-Base:Q8_0", _E5_EXPECTED),
        ("jeffh/intfloat-e5-large-v2:latest", _E5_EXPECTED),
        ("registry.local:5000/custom/my-E5-model:v1", _E5_EXPECTED),
        # qwen3-embedding family
        ("qwen3-embedding", _QWEN3_EXPECTED),
        ("qwen3-embedding:0.6b", _QWEN3_EXPECTED),
        ("hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M", _QWEN3_EXPECTED),
        # unknown / default models
        ("all-minilm:l6-v2", _DEFAULT_EXPECTED),
        ("bge-m3:latest", _DEFAULT_EXPECTED),
        ("custom/my-embedder:v1", _DEFAULT_EXPECTED),
        ("", _DEFAULT_EXPECTED),
    ],
)
def test_resolve_embedding_prefixes_presets(model: str, expected: EmbeddingPrefixes) -> None:
    assert resolve_embedding_prefixes(model) == expected


def test_resolve_embedding_prefixes_plain_overrides() -> None:
    query_only = resolve_embedding_prefixes("embeddinggemma-2:740m", query_prefix="Q: ")
    assert query_only == EmbeddingPrefixes(
        query_template="Q: {text}",
        document_template="title: {title} | text: {text}",
    )

    doc_only = resolve_embedding_prefixes("nomic-embed-text:latest", document_prefix="DOC: ")
    assert doc_only == EmbeddingPrefixes(
        query_template="search_query: {text}",
        document_template="DOC: {text}",
    )

    both = resolve_embedding_prefixes("bge-m3", query_prefix="ask: ", document_prefix="doc: ")
    assert both == EmbeddingPrefixes(
        query_template="ask: {text}",
        document_template="doc: {text}",
    )


def test_resolve_embedding_prefixes_template_overrides() -> None:
    resolved = resolve_embedding_prefixes(
        "embeddinggemma-2:740m",
        query_prefix="search({text})",
        document_prefix="[{title}] -> {text}",
    )
    assert resolved == EmbeddingPrefixes(
        query_template="search({text})",
        document_template="[{title}] -> {text}",
    )

    disabled = resolve_embedding_prefixes(
        "nomic-embed-text",
        query_prefix="{text}",
        document_prefix="{text}",
    )
    assert disabled == _DEFAULT_EXPECTED


def test_format_query_text_preserves_braces_in_code_and_json() -> None:
    prefixes = resolve_embedding_prefixes("embeddinggemma-2:740m")
    raw_query = 'How does f"{user}: {{key}}" and {"a": {1, 2}} work with {text}?'

    formatted = format_query_text(raw_query, prefixes)
    assert formatted == f"task: search result | query: {raw_query}"


def test_format_document_text_preserves_braces_and_avoids_cross_substitution() -> None:
    prefixes = resolve_embedding_prefixes("embeddinggemma-2:740m")
    code_chunk = 'data = {"title": "{title}", "text": "{text}", "fmt": f"{value:02d}"}'

    formatted = format_document_text(code_chunk, "rag/embeddings.py", prefixes)
    assert formatted == f"title: rag/embeddings.py | text: {code_chunk}"

    # A filename containing literal "{text}" must not be substituted with the document body.
    tricky_title = "template_{text}.py"
    formatted_tricky = format_document_text(code_chunk, tricky_title, prefixes)
    assert formatted_tricky == f"title: {tricky_title} | text: {code_chunk}"

    # Reversed placeholder order in a custom template must also avoid cross-substitution.
    reversed_prefixes = resolve_embedding_prefixes(
        "bge-m3",
        document_prefix="{text} (source: {title})",
    )
    assert format_document_text(code_chunk, tricky_title, reversed_prefixes) == f"{code_chunk} (source: {tricky_title})"


def test_format_document_text_without_title_placeholder() -> None:
    prefixes = resolve_embedding_prefixes("nomic-embed-text:v1.5")
    json_chunk = '{"items": [1, 2], "meta": {"ok": true}}'

    assert format_document_text(json_chunk, "payload.json", prefixes) == f"search_document: {json_chunk}"


class TestResolveEmbeddingSpec(unittest.IsolatedAsyncioTestCase):
    """Async unit tests for resolve_embedding_spec."""

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_auto_resolves_native_dimensions(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"gemma3.embedding_length": 768})

        spec = await resolve_embedding_spec("embeddinggemma-2:740m", "http://localhost:11434", "auto")

        assert spec == ResolvedEmbeddingSpec(effective_dims=768, native_dims=768, request_dimensions=None)
        mock_fetch.assert_awaited_once_with("embeddinggemma-2:740m", "http://localhost:11434")

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_auto_raises_when_embedding_length_missing(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"general.architecture": "llama"})

        with pytest.raises(
            RAGError,
            match=re.escape(
                "Could not detect embedding dimensions for model 'custom:latest'. Set rag.embedding_dims explicitly."
            ),
        ):
            await resolve_embedding_spec("custom:latest", "http://localhost:11434", "auto")

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_auto_raises_when_modelinfo_is_none(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info=None)

        with pytest.raises(RAGError, match="Could not detect embedding dimensions for model 'custom:latest'"):
            await resolve_embedding_spec("custom:latest", "http://localhost:11434", "auto")

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_connection_error_translated_to_rag_error(self, mock_fetch: AsyncMock) -> None:
        cause = ModelCapabilityError("Failed to fetch metadata for 'nomic-embed-text': connection refused")
        mock_fetch.side_effect = cause

        with pytest.raises(RAGError, match="connection refused") as exc_info:
            await resolve_embedding_spec("nomic-embed-text", "http://localhost:11434", "auto")

        assert exc_info.value.__cause__ is cause

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_explicit_dims_equal_to_native_has_no_request_dimensions(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"nomic-bert.embedding_length": 768})

        spec = await resolve_embedding_spec("nomic-embed-text", "http://localhost:11434", 768)

        assert spec == ResolvedEmbeddingSpec(effective_dims=768, native_dims=768, request_dimensions=None)

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_explicit_dims_smaller_than_native_sets_matryoshka_dimensions(
        self,
        mock_fetch: AsyncMock,
    ) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"gemma3.embedding_length": 768})

        spec = await resolve_embedding_spec("embeddinggemma-2:740m", "http://localhost:11434", 256)

        assert spec == ResolvedEmbeddingSpec(effective_dims=256, native_dims=768, request_dimensions=256)

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_explicit_dims_exceeding_native_raises_rag_error(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"gemma3.embedding_length": 768})

        with pytest.raises(
            RAGError,
            match=re.escape(
                "Configured embedding_dims (1024) exceeds native dimensions (768) for model 'embeddinggemma-2:740m'."
            ),
        ):
            await resolve_embedding_spec("embeddinggemma-2:740m", "http://localhost:11434", 1024)

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_explicit_dims_when_modelinfo_lacks_embedding_length(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info={"general.architecture": "bert"})

        spec = await resolve_embedding_spec("custom-embed:latest", "http://localhost:11434", 512)

        assert spec == ResolvedEmbeddingSpec(effective_dims=512, native_dims=None, request_dimensions=None)

    @patch("ollama_agent.rag.embeddings.fetch_model_show_info", new_callable=AsyncMock)
    async def test_explicit_dims_when_modelinfo_is_none(self, mock_fetch: AsyncMock) -> None:
        mock_fetch.return_value = ExtendedShowResponse(model_info=None)

        spec = await resolve_embedding_spec("custom-embed:latest", "http://localhost:11434", 512)

        assert spec == ResolvedEmbeddingSpec(effective_dims=512, native_dims=None, request_dimensions=None)
