"""Document discovery, validation, hashing, and loading for RAG."""

from __future__ import annotations

import hashlib
import io
import os
import zlib
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

from ..i18n import _
from .errors import RAGError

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
        ".pdf",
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

EXCLUDED_RAG_DIRS: frozenset[str] = frozenset(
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

# Bounds a single directory ingest so pointing at a virtualenv or data dump cannot embed an unbounded tree.
MAX_INDEXED_FILES = 2000
MAX_PDF_PAGES = 1000
MAX_RAG_FILE_SIZE = 10 * 1024 * 1024

_PDF_PARSE_ERRORS: tuple[type[Exception], ...] = (
    PyPdfError,
    DependencyError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    zlib.error,
    RecursionError,
)


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A single chunk extracted from a document with structural metadata."""

    content: str
    chunk_index: int
    total_chunks: int
    start_index: int
    start_line: int | None = None
    end_line: int | None = None
    section: str | None = None
    page: int | None = None


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """A validated, hashed, and decoded document ready for splitting."""

    path: Path
    file_hash: str
    ext: str
    text: str | None = None
    pages: tuple[tuple[int, str], ...] | None = None


def is_supported_rag_file(path: Path) -> bool:
    """Return whether *path* is an indexable document by extension or filename."""
    return path.suffix.lower() in SUPPORTED_RAG_EXTENSIONS or path.name.lower() in SUPPORTED_RAG_FILENAMES


def walk_files(root: Path) -> list[Path]:
    """Walk *root* deterministically while pruning build/VCS/virtualenv directories."""
    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_RAG_DIRS)
        base = Path(dirpath)
        for filename in sorted(filenames):
            file_path = base / filename
            if not file_path.is_symlink() and file_path.is_file():
                collected.append(file_path)
    return collected


def _extract_pdf_pages(reader: PdfReader, path: Path) -> list[tuple[int, str]]:
    """Extract non-empty 1-based page texts while enforcing page count and size caps."""
    page_count = len(reader.pages)
    if page_count > MAX_PDF_PAGES:
        raise RAGError(
            _(
                "PDF has too many pages: {path} ({pages} pages, limit is {max_pages})",
                path=path,
                pages=page_count,
                max_pages=MAX_PDF_PAGES,
            )
        )

    pages: list[tuple[int, str]] = []
    total_chars = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        total_chars += len(text)
        if total_chars > MAX_RAG_FILE_SIZE:
            raise RAGError(_("Extracted PDF text exceeds size limit: {path}", path=path))
        pages.append((page_num, text))
    return pages


def _load_pdf(path: Path, raw: bytes, file_hash: str) -> LoadedDocument:
    """Parse PDF bytes into non-empty 1-based page tuples."""
    try:
        reader = PdfReader(io.BytesIO(raw))
        is_encrypted = reader.is_encrypted
    except _PDF_PARSE_ERRORS as e:
        raise RAGError(_("Failed to parse PDF file {path}: {e}", path=path, e=e)) from e

    if is_encrypted:
        raise RAGError(_("Encrypted PDF files are not supported: {path}", path=path))

    try:
        pages = _extract_pdf_pages(reader, path)
    except _PDF_PARSE_ERRORS as e:
        raise RAGError(_("Failed to parse PDF file {path}: {e}", path=path, e=e)) from e

    if not pages:
        raise RAGError(_("PDF contains no extractable text: {path}", path=path))

    return LoadedDocument(path=path, file_hash=file_hash, ext=".pdf", pages=tuple(pages))


def load_document(path: Path) -> LoadedDocument:
    """Validate, hash, and load a supported file into a LoadedDocument."""
    if not is_supported_rag_file(path):
        raise RAGError(_("Unsupported file type: {file_path}", file_path=path))

    try:
        file_size = path.stat().st_size
    except OSError as e:
        raise RAGError(_("Failed to read file {file_path}: {e}", file_path=path, e=e)) from e

    if file_size > MAX_RAG_FILE_SIZE:
        raise RAGError(
            _(
                "File too large: {file_path} ({file_size} bytes, limit is {max_file_size} bytes)",
                file_path=path,
                file_size=file_size,
                max_file_size=MAX_RAG_FILE_SIZE,
            )
        )

    try:
        raw = path.read_bytes()
    except OSError as e:
        raise RAGError(_("Failed to read file {file_path}: {e}", file_path=path, e=e)) from e

    file_hash = hashlib.sha256(raw).hexdigest()
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path, raw, file_hash)

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise RAGError(_("Could not decode file: {path}", path=path)) from e

    return LoadedDocument(path=path, file_hash=file_hash, ext=ext, text=text)


__all__ = [
    "EXCLUDED_RAG_DIRS",
    "MAX_INDEXED_FILES",
    "MAX_PDF_PAGES",
    "MAX_RAG_FILE_SIZE",
    "SUPPORTED_RAG_EXTENSIONS",
    "SUPPORTED_RAG_FILENAMES",
    "DocumentChunk",
    "LoadedDocument",
    "is_supported_rag_file",
    "load_document",
    "walk_files",
]
