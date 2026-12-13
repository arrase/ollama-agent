"""Unit tests for RAG document discovery, loading, and structure-aware splitting."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PdfWriter
from pypdf.errors import DependencyError, LimitReachedError
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ollama_agent.rag.documents import (
    EXCLUDED_RAG_DIRS,
    MAX_INDEXED_FILES,
    MAX_PDF_PAGES,
    MAX_RAG_FILE_SIZE,
    SUPPORTED_RAG_EXTENSIONS,
    SUPPORTED_RAG_FILENAMES,
    DocumentChunk,
    LoadedDocument,
    is_supported_rag_file,
    load_document,
    walk_files,
)
from ollama_agent.rag.errors import RAGError
from ollama_agent.rag.splitter import split_document


def _build_pdf_bytes(pages_text: list[str], *, encrypt_key: str | None = None) -> bytes:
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
    if encrypt_key is not None:
        writer.encrypt(encrypt_key)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_doc(text: str, ext: str, name: str = "sample") -> LoadedDocument:
    """Create an in-memory LoadedDocument for splitter unit tests."""
    return LoadedDocument(
        path=Path(f"{name}{ext}"),
        file_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ext=ext,
        text=text,
    )


def _assert_chunk_sequence(chunks: list[DocumentChunk]) -> None:
    """Assert sequential 0-based `chunk_index` and consistent `total_chunks`."""
    total = len(chunks)
    assert [c.chunk_index for c in chunks] == list(range(total))
    assert all(c.total_chunks == total for c in chunks)


class TestFileDiscovery:
    """Tests for supported file checks and deterministic directory walking."""

    def test_constants_include_pdf_and_limits(self) -> None:
        assert ".pdf" in SUPPORTED_RAG_EXTENSIONS
        assert len(SUPPORTED_RAG_EXTENSIONS) == 33
        assert "dockerfile" in SUPPORTED_RAG_FILENAMES
        assert ".env.example" in SUPPORTED_RAG_FILENAMES
        assert ".git" in EXCLUDED_RAG_DIRS
        assert ".venv" in EXCLUDED_RAG_DIRS
        assert MAX_INDEXED_FILES == 2000
        assert MAX_PDF_PAGES == 1000
        assert MAX_RAG_FILE_SIZE == 10 * 1024 * 1024

    def test_is_supported_rag_file(self) -> None:
        assert is_supported_rag_file(Path("notes.md"))
        assert is_supported_rag_file(Path("REPORT.PDF"))
        assert is_supported_rag_file(Path("Dockerfile"))
        assert is_supported_rag_file(Path("Makefile"))
        assert is_supported_rag_file(Path(".env.example"))
        assert not is_supported_rag_file(Path(".env"))
        assert not is_supported_rag_file(Path("archive.bin"))
        assert not is_supported_rag_file(Path("image.png"))

    def test_walk_files_sorted_prunes_excluded_dirs_and_skips_symlinks(self, tmp_path: Path) -> None:
        (tmp_path / "b.txt").write_text("b", encoding="utf-8")
        (tmp_path / "a.py").write_text("a", encoding="utf-8")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.md").write_text("c", encoding="utf-8")

        for excluded in (".git", ".venv", "node_modules", "__pycache__"):
            excluded_dir = tmp_path / excluded
            excluded_dir.mkdir()
            (excluded_dir / "ignored.py").write_text("x", encoding="utf-8")

        link_file = tmp_path / "link.txt"
        link_file.symlink_to(tmp_path / "b.txt")

        found = walk_files(tmp_path)
        assert found == [tmp_path / "a.py", tmp_path / "b.txt", sub / "c.md"]


class TestLoadDocument:
    """Tests for validation, hashing, encoding, and PDF loading."""

    def test_load_utf8_and_hash_determinism(self, tmp_path: Path) -> None:
        file_a = tmp_path / "a.txt"
        file_b = tmp_path / "b.txt"
        file_c = tmp_path / "c.txt"
        file_a.write_text("Hello, world!\n", encoding="utf-8")
        file_b.write_text("Hello, world!\n", encoding="utf-8")
        file_c.write_text("Different text\n", encoding="utf-8")

        doc_a = load_document(file_a)
        doc_b = load_document(file_b)
        doc_c = load_document(file_c)

        expected_hash = hashlib.sha256(b"Hello, world!\n").hexdigest()
        assert doc_a.path == file_a
        assert doc_a.ext == ".txt"
        assert doc_a.text == "Hello, world!\n"
        assert doc_a.pages is None
        assert doc_a.file_hash == expected_hash
        assert doc_a.file_hash == doc_b.file_hash
        assert doc_a.file_hash != doc_c.file_hash

    def test_load_utf8_with_bom(self, tmp_path: Path) -> None:
        raw = b"\xef\xbb\xbfHello BOM!\n"
        path = tmp_path / "bom.txt"
        path.write_bytes(raw)

        doc = load_document(path)
        assert doc.text == "Hello BOM!\n"
        assert doc.file_hash == hashlib.sha256(raw).hexdigest()

    def test_load_invalid_utf8_raises_rag_error(self, tmp_path: Path) -> None:
        path = tmp_path / "latin.txt"
        path.write_bytes("Café".encode("latin-1"))

        with pytest.raises(RAGError, match="Could not decode file"):
            load_document(path)

    def test_load_extensionless_and_env_files(self, tmp_path: Path) -> None:
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text("FROM python:3.11-slim\n", encoding="utf-8")
        doc_docker = load_document(dockerfile)
        assert doc_docker.ext == ""
        assert doc_docker.text == "FROM python:3.11-slim\n"

        env_example = tmp_path / ".env.example"
        env_example.write_text("API_KEY=changeme\n", encoding="utf-8")
        doc_env = load_document(env_example)
        assert doc_env.text == "API_KEY=changeme\n"

        secret_env = tmp_path / ".env"
        secret_env.write_text("API_KEY=secret\n", encoding="utf-8")
        with pytest.raises(RAGError, match="Unsupported file type"):
            load_document(secret_env)

    def test_load_unsupported_extension_raises_rag_error(self, tmp_path: Path) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"\x00\x01\x02")

        with pytest.raises(RAGError, match="Unsupported file type"):
            load_document(path)

    def test_load_oversized_file_raises_rag_error(self, tmp_path: Path) -> None:
        path = tmp_path / "big.txt"
        path.write_text("x" * 128, encoding="utf-8")

        with (
            patch("ollama_agent.rag.documents.MAX_RAG_FILE_SIZE", 64),
            pytest.raises(RAGError, match="File too large"),
        ):
            load_document(path)

    def test_load_missing_file_raises_rag_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.txt"

        with pytest.raises(RAGError, match="Failed to read file"):
            load_document(missing)


class TestPDFDocuments:
    """Tests for real PDF loading and page-preserving splitting."""

    def test_load_and_split_multipage_pdf(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "manual.pdf"
        raw = _build_pdf_bytes(
            [
                "Page one alpha beta gamma delta epsilon zeta eta theta.",
                "Page two iota kappa lambda mu nu xi omicron pi rho.",
            ]
        )
        pdf_path.write_bytes(raw)

        doc = load_document(pdf_path)
        assert doc.ext == ".pdf"
        assert doc.text is None
        assert doc.pages is not None
        assert [p for p, _ in doc.pages] == [1, 2]
        assert "Page one" in doc.pages[0][1]
        assert "Page two" in doc.pages[1][1]
        assert doc.file_hash == hashlib.sha256(raw).hexdigest()

        chunks = split_document(doc, chunk_size=35, chunk_overlap=5)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 4
        assert any(c.page == 1 for c in chunks)
        assert any(c.page == 2 for c in chunks)
        assert all(c.page in {1, 2} for c in chunks)
        assert all(c.start_line is None and c.end_line is None for c in chunks)

    def test_pdf_skips_blank_pages_preserving_original_page_numbers(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "sparse.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["First page content", "", "Third page content"]))

        doc = load_document(pdf_path)
        assert doc.pages is not None
        assert [page_num for page_num, _ in doc.pages] == [1, 3]

        chunks = split_document(doc, chunk_size=200, chunk_overlap=20)
        _assert_chunk_sequence(chunks)
        assert [c.page for c in chunks] == [1, 3]

    def test_encrypted_pdf_raises_rag_error(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "secret.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["Secret text"], encrypt_key="test-key"))

        with pytest.raises(RAGError, match="Encrypted PDF files are not supported"):
            load_document(pdf_path)

    def test_blank_pdf_raises_rag_error(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "blank.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["", ""]))

        with pytest.raises(RAGError, match="PDF contains no extractable text"):
            load_document(pdf_path)

    @pytest.mark.parametrize("payload", [b"not a valid pdf file", b""])
    def test_corrupt_pdf_raises_rag_error(self, tmp_path: Path, payload: bytes) -> None:
        pdf_path = tmp_path / "corrupt.pdf"
        pdf_path.write_bytes(payload)

        with pytest.raises(RAGError, match="Failed to parse PDF file"):
            load_document(pdf_path)

    @pytest.mark.parametrize(
        "exc",
        [
            LimitReachedError("decompression bomb"),
            DependencyError("cryptography required"),
            zlib.error("corrupt flate stream"),
            KeyError("/Font"),
            TypeError("bad xref"),
            IndexError("missing object"),
            RecursionError("cyclic pdf tree"),
        ],
    )
    def test_pdf_parser_exceptions_wrapped_as_rag_error(self, tmp_path: Path, exc: Exception) -> None:
        pdf_path = tmp_path / "broken.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["Valid placeholder page"]))

        mock_page = MagicMock()
        mock_page.extract_text.side_effect = exc
        mock_reader = MagicMock(is_encrypted=False, pages=[mock_page])

        with (
            patch("ollama_agent.rag.documents.PdfReader", return_value=mock_reader),
            pytest.raises(RAGError, match="Failed to parse PDF file"),
        ):
            load_document(pdf_path)

    def test_pdf_exceeding_page_limit_raises_rag_error(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "many_pages.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["Page 1", "Page 2", "Page 3"]))

        with (
            patch("ollama_agent.rag.documents.MAX_PDF_PAGES", 2),
            pytest.raises(RAGError, match="PDF has too many pages"),
        ):
            load_document(pdf_path)

    def test_pdf_extracted_text_exceeding_size_limit_raises_rag_error(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "bomb.pdf"
        pdf_path.write_bytes(_build_pdf_bytes(["Valid page"]))

        big_page = MagicMock()
        big_page.extract_text.return_value = "A" * 600
        mock_reader = MagicMock(is_encrypted=False, pages=[big_page, big_page])

        with (
            patch("ollama_agent.rag.documents.PdfReader", return_value=mock_reader),
            patch("ollama_agent.rag.documents.MAX_RAG_FILE_SIZE", 1000),
            pytest.raises(RAGError, match="Extracted PDF text exceeds size limit"),
        ):
            load_document(pdf_path)


class TestCodeSplitters:
    """Tests for Python, JS/TS, JSX/TSX, Go, Rust, and mapped language splitters."""

    def test_python_splitter_handles_indented_and_async_methods_with_lines(self) -> None:
        source = (
            "class Service:\n"
            "    def sync_work(self, x: int) -> int:\n"
            "        result = x + 1\n"
            "        return result\n"
            "\n"
            "    async def async_work(self, y: int) -> int:\n"
            "        total = y * 2\n"
            "        return total\n"
            "\n"
            "async def top_level() -> str:\n"
            "    return 'done'\n"
        )
        chunks = split_document(_make_doc(source, ".py"), chunk_size=110, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 3

        lines = source.splitlines()
        for chunk in chunks:
            assert chunk.start_index >= 0
            assert source[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content
            assert chunk.start_line is not None
            assert chunk.end_line is not None
            assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)

        async_chunk = next(c for c in chunks if "async def async_work" in c.content)
        assert async_chunk.start_line == 6
        assert async_chunk.end_line == 8

        top_chunk = next(c for c in chunks if "async def top_level" in c.content)
        assert top_chunk.start_line == 10
        assert top_chunk.end_line == 11

    @pytest.mark.parametrize(
        ("ext", "source"),
        [
            (
                ".js",
                "function alpha(x) {\n  return x + 1;\n}\n\nfunction beta(y) {\n  return y * 2;\n}\n",
            ),
            (
                ".ts",
                "export interface Item {\n  id: number;\n}\n\nexport function formatItem(item: Item): string {\n"
                "  return String(item.id);\n}\n",
            ),
            (
                ".jsx",
                "export function Card({ title }) {\n  return (\n    <section>\n      <Header text={title} />\n"
                "      <Footer label='ok' />\n    </section>\n  );\n}\n",
            ),
            (
                ".tsx",
                "type Props = { name: string };\n\nexport const Badge = ({ name }: Props) => (\n"
                "  <div className='badge'>\n    <Icon kind='star' />\n    <span>{name}</span>\n  </div>\n);\n",
            ),
            (
                ".go",
                "package main\n\nfunc add(a int, b int) int {\n\treturn a + b\n}\n\n"
                "func mul(a int, b int) int {\n\treturn a * b\n}\n",
            ),
            (
                ".rs",
                "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n"
                "pub fn mul(a: i32, b: i32) -> i32 {\n    a * b\n}\n",
            ),
            (
                ".cpp",
                "int add(int a, int b) {\n    return a + b;\n}\n\nint mul(int a, int b) {\n    return a * b;\n}\n",
            ),
            (
                ".java",
                "class Calc {\n    int add(int a, int b) {\n        return a + b;\n    }\n\n"
                "    int mul(int a, int b) {\n        return a * b;\n    }\n}\n",
            ),
        ],
    )
    def test_language_splitters_preserve_offsets_and_line_spans(self, ext: str, source: str) -> None:
        chunks = split_document(_make_doc(source, ext), chunk_size=75, chunk_overlap=10)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 2

        total_lines = len(source.splitlines())
        for chunk in chunks:
            assert chunk.start_index >= 0
            assert source[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content
            assert chunk.start_line is not None
            assert chunk.end_line is not None
            assert 1 <= chunk.start_line <= chunk.end_line <= total_lines

    @pytest.mark.parametrize("ext", [".jsx", ".tsx"])
    def test_js_framework_splitter_enforces_chunk_size_and_preserves_lines(self, ext: str) -> None:
        # Plain statements without JSX/component delimiters overwhelm JSFrameworkTextSplitter without fallback.
        source = "\n".join(
            [
                "const prefix = 'start';",
                *[f"const line_{i:02d} = '{'x' * 30}';" for i in range(10)],
                "const suffix = 'end';",
            ]
        )
        chunks = split_document(_make_doc(source, ext), chunk_size=80, chunk_overlap=10)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 4
        total_lines = len(source.splitlines())
        for chunk in chunks:
            assert len(chunk.content) <= 80
            assert chunk.start_index >= 0
            assert source[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content
            assert chunk.start_line is not None
            assert chunk.end_line is not None
            assert 1 <= chunk.start_line <= chunk.end_line <= total_lines


class TestMarkdownSplitter:
    """Tests for the two-stage fence-aware Markdown splitter."""

    def test_code_fence_comments_not_treated_as_headings_and_indentation_preserved(self) -> None:
        md = (
            "# Guide\n"
            "\n"
            "Intro text.\n"
            "\n"
            "## Python Example\n"
            "\n"
            "```python\n"
            "# top-level comment is not a heading\n"
            "def greet(name):\n"
            "    # indented comment is not a heading\n"
            "    if name:\n"
            "        return f'Hi {name}'\n"
            "    return 'Hi'\n"
            "```\n"
            "\n"
            "### Details\n"
            "\n"
            "Closing paragraph.\n"
        )
        chunks = split_document(_make_doc(md, ".md"), chunk_size=500, chunk_overlap=20)
        _assert_chunk_sequence(chunks)

        assert [c.section for c in chunks] == [
            "Guide",
            "Guide > Python Example",
            "Guide > Python Example > Details",
        ]

        code_chunk = chunks[1]
        assert "# top-level comment is not a heading\n" in code_chunk.content
        assert "    # indented comment is not a heading\n" in code_chunk.content
        assert "        return f'Hi {name}'\n" in code_chunk.content
        assert code_chunk.start_line == 5
        assert code_chunk.end_line == 14
        assert md[code_chunk.start_index : code_chunk.start_index + len(code_chunk.content)] == code_chunk.content

        details_chunk = chunks[2]
        assert details_chunk.start_line == 16
        assert details_chunk.end_line == 18
        assert (
            md[details_chunk.start_index : details_chunk.start_index + len(details_chunk.content)]
            == details_chunk.content
        )

    def test_tilde_and_longer_backtick_fences_and_heading_stack_pops(self) -> None:
        md = (
            "Preamble before headings.\n"
            "\n"
            "# Chapter 1\n"
            "Overview.\n"
            "## Nested Fence\n"
            "````markdown\n"
            "```python\n"
            "# still inside four-backtick fence\n"
            "```\n"
            "## still inside four-backtick fence\n"
            "````\n"
            "### Tilde Fence\n"
            "~~~bash\n"
            "# bash comment\n"
            "```\n"
            "## still inside tilde fence\n"
            "~~~\n"
            "#### Deep Note\n"
            "Leaf content.\n"
            "## Sibling Section\n"
            "Back to level two.\n"
            "# Chapter 2\n"
            "Fresh top section.\n"
        )
        chunks = split_document(_make_doc(md, ".md"), chunk_size=500, chunk_overlap=0)
        _assert_chunk_sequence(chunks)

        assert [c.section for c in chunks] == [
            None,
            "Chapter 1",
            "Chapter 1 > Nested Fence",
            "Chapter 1 > Nested Fence > Tilde Fence",
            "Chapter 1 > Nested Fence > Tilde Fence > Deep Note",
            "Chapter 1 > Sibling Section",
            "Chapter 2",
        ]
        for chunk in chunks:
            assert md[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content

    def test_large_markdown_section_subsplits_with_accurate_global_lines(self) -> None:
        md = (
            "# Header\n"
            "\n"
            "First paragraph with enough words to fill a chunk cleanly.\n"
            "\n"
            "Second paragraph also long enough to require its own chunk.\n"
            "\n"
            "Third paragraph sitting right at the end of the section.\n"
        )
        chunks = split_document(_make_doc(md, ".md"), chunk_size=80, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 3
        assert all(c.section == "Header" for c in chunks)
        for chunk in chunks:
            assert md[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content
        assert chunks[0].start_line == 1
        assert chunks[-1].end_line == 7

    def test_markdown_stage2_does_not_split_fenced_code_on_hash_comments(self) -> None:
        md = (
            "# Script\n"
            "\n"
            "Intro paragraph explaining the script below.\n"
            "\n"
            "```python\n"
            "# step one comment\n"
            "x = 1\n"
            "# step two comment\n"
            "y = 2\n"
            "```\n"
            "\n"
            "Trailing explanation after the fenced code block.\n"
        )
        chunks = split_document(_make_doc(md, ".md"), chunk_size=95, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        code_chunks = [c for c in chunks if "x = 1" in c.content]
        assert len(code_chunks) == 1
        assert "# step one comment\nx = 1\n# step two comment\ny = 2" in code_chunks[0].content
        for chunk in chunks:
            assert md[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content

    def test_markdown_unicode_line_separator_keeps_line_number_parity(self) -> None:
        md = "# First\nLine with\u2028unicode separator\n## Second\nTarget line.\n"
        chunks = split_document(_make_doc(md, ".md"), chunk_size=200, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert [c.section for c in chunks] == ["First", "First > Second"]
        # Only '\n' advances line numbers, matching _newline_offsets.
        assert (chunks[0].start_line, chunks[0].end_line) == (1, 2)
        assert (chunks[1].start_line, chunks[1].end_line) == (3, 4)
        for chunk in chunks:
            assert md[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content

    def test_markdown_atx_closing_hashes_empty_headings_and_tilde_info_strings(self) -> None:
        md = (
            "   \n"
            "# Overview ##   \n"
            "Intro.\n"
            "## C#\n"
            "Body about C#.\n"
            "##   \n"
            "## ###\n"
            "~~~foo~bar\n"
            "# not a heading inside tilde fence\n"
            "~~~\n"
            "## Trailing ### \t\n"
            "Final body.\n"
        )
        chunks = split_document(_make_doc(md, ".md"), chunk_size=300, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert [c.section for c in chunks] == [
            "Overview",
            "Overview > C#",
            "Overview > Trailing",
        ]
        assert chunks[0].start_line == 2
        assert "# not a heading inside tilde fence" in chunks[1].content
        for chunk in chunks:
            assert md[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content


class TestJSONSplitter:
    """Tests for structural JSON splitting and fallback behavior."""

    def test_nested_json_object_splits_structurally(self) -> None:
        payload = {
            "service": {"host": "localhost", "description": "a" * 60},
            "database": {"url": "postgres://db", "notes": "b" * 60},
            "cache": {"backend": "redis", "notes": "c" * 60},
        }
        text = json.dumps(payload, indent=2)
        chunks = split_document(_make_doc(text, ".json"), chunk_size=120, chunk_overlap=10)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk.content) <= 120
            parsed = json.loads(chunk.content)
            assert isinstance(parsed, dict)

    def test_json_oversized_string_value_is_bounded_by_chunk_size(self) -> None:
        payload = {"id": 1, "blob": "a" * 400, "tail": "ok"}
        chunks = split_document(_make_doc(json.dumps(payload), ".json"), chunk_size=80, chunk_overlap=10)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 5
        assert all(len(chunk.content) <= 80 for chunk in chunks)

    def test_json_deeply_nested_recursion_falls_back_to_generic(self) -> None:
        deep_json = '{"a":' * 1200 + "1" + "}" * 1200
        chunks = split_document(_make_doc(deep_json, ".json"), chunk_size=200, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 10
        assert all(len(chunk.content) <= 200 for chunk in chunks)
        assert chunks[0].start_line == 1

    def test_root_json_array_splits_with_convert_lists(self) -> None:
        payload = [{"id": i, "summary": f"record-{i}-" + "x" * 40} for i in range(5)]
        text = json.dumps(payload)
        chunks = split_document(_make_doc(text, ".json"), chunk_size=90, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 3
        for chunk in chunks:
            parsed = json.loads(chunk.content)
            assert isinstance(parsed, dict)

    def test_invalid_json_and_scalar_fall_back_to_generic_splitter(self) -> None:
        bad_json = '{"unclosed": "value"\nline two of broken json\n'
        chunks_bad = split_document(_make_doc(bad_json, ".json"), chunk_size=200, chunk_overlap=0)
        _assert_chunk_sequence(chunks_bad)
        assert len(chunks_bad) == 1
        assert chunks_bad[0].start_line == 1
        assert chunks_bad[0].end_line == 2

        scalar_json = '"just a scalar json string"'
        chunks_scalar = split_document(_make_doc(scalar_json, ".json"), chunk_size=200, chunk_overlap=0)
        _assert_chunk_sequence(chunks_scalar)
        assert len(chunks_scalar) == 1
        assert chunks_scalar[0].content == scalar_json
        assert chunks_scalar[0].start_line == 1


class TestCSVSplitter:
    """Tests for header-repeating CSV splitting and edge cases."""

    def test_csv_repeats_header_and_tracks_line_spans(self) -> None:
        csv_text = (
            "name,role,city\nAlice,Engineer,Madrid\nBob,Designer,Paris\nCharlie,Manager,London\nDiana,Analyst,Berlin\n"
        )
        chunks = split_document(_make_doc(csv_text, ".csv"), chunk_size=65, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.content.splitlines()[0] == "name,role,city"
            assert len(chunk.content) <= 65

        assert chunks[0].start_line == 2
        assert chunks[-1].end_line == 5
        for prev_chunk, next_chunk in itertools.pairwise(chunks):
            assert prev_chunk.end_line is not None
            assert next_chunk.start_line == prev_chunk.end_line + 1

    def test_csv_oversized_single_row_and_header_only(self) -> None:
        oversized_csv = "id,note\n1,short\n2," + ("z" * 120) + "\n3,end\n"
        chunks = split_document(_make_doc(oversized_csv, ".csv"), chunk_size=40, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) == 3
        assert all(c.content.startswith("id,note\n") for c in chunks)
        assert (chunks[0].start_line, chunks[0].end_line) == (2, 2)
        assert (chunks[1].start_line, chunks[1].end_line) == (3, 3)
        assert "z" * 120 in chunks[1].content
        assert (chunks[2].start_line, chunks[2].end_line) == (4, 4)

        header_only = "col_a,col_b\n"
        header_chunks = split_document(_make_doc(header_only, ".csv"), chunk_size=50, chunk_overlap=0)
        _assert_chunk_sequence(header_chunks)
        assert len(header_chunks) == 1
        assert header_chunks[0].content == "col_a,col_b"
        assert (header_chunks[0].start_line, header_chunks[0].end_line) == (1, 1)

    def test_csv_multiline_quoted_field_line_numbers(self) -> None:
        csv_text = 'name,note\nAlice,"line one\nline two"\nBob,plain\n'
        chunks = split_document(_make_doc(csv_text, ".csv"), chunk_size=40, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) == 2
        assert (chunks[0].start_line, chunks[0].end_line) == (2, 3)
        assert (chunks[1].start_line, chunks[1].end_line) == (4, 4)

    def test_csv_field_exceeding_csv_limit_falls_back_to_generic_splitter(self) -> None:
        csv_text = f"a,b\n1,{'x' * 140_000}\n"
        chunks = split_document(_make_doc(csv_text, ".csv"), chunk_size=50_000, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 3
        assert chunks[0].start_line == 1


class TestHTMLSplitter:
    """Tests for HTML script/style stripping and heading-section extraction."""

    def test_html_strips_script_style_noscript_and_captures_heading_sections(self) -> None:
        html = (
            "<html>\n"
            "  <head>\n"
            "    <style>body { color: red; }</style>\n"
            "    <script>const secretToken = 'hidden';</script>\n"
            "  </head>\n"
            "  <body>\n"
            "    <noscript>Enable JavaScript</noscript>\n"
            "    <h1>API Docs</h1>\n"
            "    <p>Welcome to the &amp; docs.</p>\n"
            "    <h2>Authentication</h2>\n"
            "    <p>Send a bearer token.</p>\n"
            "    <h3>Token Refresh</h3>\n"
            "    <p>Call the refresh endpoint.</p>\n"
            "    <h2>Endpoints</h2>\n"
            "    <p>List all items.</p>\n"
            "    <script>console.log('ignored');</script>\n"
            "  </body>\n"
            "</html>\n"
        )
        chunks = split_document(_make_doc(html, ".html"), chunk_size=300, chunk_overlap=0)
        _assert_chunk_sequence(chunks)

        joined = "\n".join(c.content for c in chunks)
        assert "color: red" not in joined
        assert "secretToken" not in joined
        assert "Enable JavaScript" not in joined
        assert "console.log" not in joined
        assert "Welcome to the & docs." in joined

        assert [c.section for c in chunks] == [
            "API Docs",
            "API Docs > Authentication",
            "API Docs > Authentication > Token Refresh",
            "API Docs > Endpoints",
        ]

    def test_html_only_scripts_returns_empty(self) -> None:
        html = "<script>alert(1)</script><style>p { margin: 0; }</style>"
        assert split_document(_make_doc(html, ".html"), chunk_size=200, chunk_overlap=0) == []

    def test_html_large_section_subsplits_and_separates_table_cells(self) -> None:
        body_words = " ".join(f"word{i}" for i in range(40))
        html = (
            "<h1>Guide</h1><h2>Reference</h2>"
            f"<p>{body_words}</p>"
            "<table><tr><td>Alice</td><td>Engineer</td></tr></table>"
        )
        chunks = split_document(_make_doc(html, ".html"), chunk_size=90, chunk_overlap=10)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 3
        assert all(c.section == "Guide > Reference" for c in chunks)
        joined = "\n".join(c.content for c in chunks)
        assert "Alice" in joined
        assert "Engineer" in joined
        assert "AliceEngineer" not in joined

    def test_html_unclosed_and_mismatched_headings_do_not_swallow_body(self) -> None:
        html = (
            "<h1>Unclosed Top"
            "<p>Paragraph after unclosed h1.</p>"
            "<h2>Mismatched Heading</h3>"
            "<div>Body after mismatched heading.</div>"
            "<h1>Trailing Unclosed"
        )
        chunks = split_document(_make_doc(html, ".html"), chunk_size=300, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert [c.section for c in chunks] == [
            "Unclosed Top",
            "Unclosed Top > Mismatched Heading",
            "Trailing Unclosed",
        ]
        assert "Paragraph after unclosed h1." in chunks[0].content
        assert "Body after mismatched heading." in chunks[1].content
        assert "Trailing Unclosed" in chunks[2].content


class TestGenericAndEmptyDocuments:
    """Tests for generic text splitting and empty/whitespace handling."""

    def test_generic_text_and_extensionless_document(self) -> None:
        text = "Line one.\nLine two.\nLine three.\nLine four.\n"
        chunks = split_document(_make_doc(text, ".txt"), chunk_size=22, chunk_overlap=0)
        _assert_chunk_sequence(chunks)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert text[chunk.start_index : chunk.start_index + len(chunk.content)] == chunk.content
            assert chunk.start_line is not None
            assert chunk.end_line is not None
            assert chunk.section is None
            assert chunk.page is None

        dockerfile_doc = _make_doc("FROM python:3.11\nRUN echo ok\n", "", name="Dockerfile")
        docker_chunks = split_document(dockerfile_doc, chunk_size=100, chunk_overlap=0)
        _assert_chunk_sequence(docker_chunks)
        assert len(docker_chunks) == 1
        assert (docker_chunks[0].start_line, docker_chunks[0].end_line) == (1, 2)

    @pytest.mark.parametrize(
        "doc",
        [
            _make_doc("", ".txt"),
            _make_doc("   \n\t\n  ", ".md"),
            _make_doc("   \n", ".csv"),
            LoadedDocument(path=Path("empty.txt"), file_hash="0", ext=".txt", text=None),
            LoadedDocument(path=Path("empty.pdf"), file_hash="0", ext=".pdf", pages=()),
        ],
    )
    def test_empty_or_whitespace_documents_return_empty_list(self, doc: LoadedDocument) -> None:
        assert split_document(doc, chunk_size=100, chunk_overlap=10) == []
