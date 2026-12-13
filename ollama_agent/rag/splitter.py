"""Structure-aware document splitting for RAG."""

from __future__ import annotations

import csv
import io
import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

from langchain_text_splitters import (
    JSFrameworkTextSplitter,
    Language,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)

from .documents import DocumentChunk, LoadedDocument

_PYTHON_SEPARATORS: tuple[str, ...] = (
    "\nclass ",
    "\ndef ",
    "\nasync def ",
    "\n    def ",
    "\n    async def ",
    "\n\tdef ",
    "\n\tasync def ",
    "\n\n",
    "\n",
    " ",
    "",
)
_JS_FRAMEWORK_EXTENSIONS: frozenset[str] = frozenset({".jsx", ".tsx"})
_CODE_LANGUAGE_BY_EXT: dict[str, Language] = {
    ".js": Language.JS,
    ".ts": Language.TS,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".c": Language.CPP,
    ".cpp": Language.CPP,
    ".h": Language.CPP,
    ".hpp": Language.CPP,
    ".java": Language.JAVA,
    ".kt": Language.KOTLIN,
    ".rst": Language.RST,
    ".ps1": Language.POWERSHELL,
}

_MD_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`]*$|(~{3,}))")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
_MD_HEADING_RE = re.compile(r"^ {0,3}(#{1,4})[ \t]+")
_MARKDOWN_SUBSPLIT_SEPARATORS: tuple[str, ...] = ("\n```\n", "\n~~~\n", "\n\n", "\n", " ", "")

_HTML_SKIP_TAGS: frozenset[str] = frozenset({"script", "style", "noscript"})
_HTML_HEADING_LEVELS: dict[str, int] = {"h1": 1, "h2": 2, "h3": 3}
_HTML_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dt",
        "figcaption",
        "footer",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)


@dataclass(frozen=True, slots=True)
class _RawChunk:
    content: str
    start_index: int
    start_line: int | None = None
    end_line: int | None = None
    section: str | None = None
    page: int | None = None


@dataclass(frozen=True, slots=True)
class _MarkdownSection:
    text: str
    base_offset: int
    base_line: int
    section: str | None


def _newline_offsets(text: str) -> list[int]:
    """Return sorted character indices of every newline in *text*."""
    offsets: list[int] = []
    pos = text.find("\n")
    while pos != -1:
        offsets.append(pos)
        pos = text.find("\n", pos + 1)
    return offsets


def _line_span(
    newline_offsets: list[int],
    start_index: int,
    length: int,
    *,
    base_line: int = 1,
) -> tuple[int | None, int | None]:
    """Return 1-based `(start_line, end_line)` for a span, or `(None, None)` if unlocated."""
    if start_index < 0 or length <= 0:
        return (None, None)
    start_line = base_line + bisect_left(newline_offsets, start_index)
    end_line = base_line + bisect_left(newline_offsets, start_index + length - 1)
    return (start_line, end_line)


def _finalize_chunks(raw_chunks: list[_RawChunk]) -> list[DocumentChunk]:
    """Assign sequential `chunk_index` and `total_chunks` to raw chunks."""
    total = len(raw_chunks)
    return [
        DocumentChunk(
            content=raw.content,
            chunk_index=idx,
            total_chunks=total,
            start_index=raw.start_index,
            start_line=raw.start_line,
            end_line=raw.end_line,
            section=raw.section,
            page=raw.page,
        )
        for idx, raw in enumerate(raw_chunks)
    ]


def _split_with_splitter(
    text: str,
    splitter: RecursiveCharacterTextSplitter,
    *,
    base_offset: int = 0,
    base_line: int | None = 1,
    section: str | None = None,
    page: int | None = None,
) -> list[_RawChunk]:
    """Split *text* with *splitter* and attach accurate line spans."""
    offsets = _newline_offsets(text) if base_line is not None else []
    raw_chunks: list[_RawChunk] = []
    for item in splitter.create_documents([text]):
        content = item.page_content
        if not content.strip():
            continue
        local_start = int(item.metadata["start_index"])
        global_start = base_offset + local_start if base_offset >= 0 and local_start >= 0 else -1
        start_line, end_line = (
            _line_span(offsets, local_start, len(content), base_line=base_line)
            if base_line is not None
            else (None, None)
        )
        raw_chunks.append(
            _RawChunk(
                content=content,
                start_index=global_start,
                start_line=start_line,
                end_line=end_line,
                section=section,
                page=page,
            )
        )
    return raw_chunks


def _enforce_chunk_limit(
    raw_chunks: list[_RawChunk],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[_RawChunk]:
    """Sub-split any chunk exceeding *chunk_size* while preserving line spans and metadata."""
    if all(len(chunk.content) <= chunk_size for chunk in raw_chunks):
        return raw_chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    bounded: list[_RawChunk] = []
    for raw in raw_chunks:
        if len(raw.content) <= chunk_size:
            bounded.append(raw)
        else:
            bounded.extend(
                _split_with_splitter(
                    raw.content,
                    splitter,
                    base_offset=raw.start_index,
                    base_line=raw.start_line,
                    section=raw.section,
                    page=raw.page,
                )
            )
    return bounded


def _split_generic(text: str, *, chunk_size: int, chunk_overlap: int) -> list[_RawChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return _split_with_splitter(text, splitter)


def _build_text_splitter(
    ext: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    """Return the appropriate RecursiveCharacterTextSplitter for *ext*."""
    if ext == ".py":
        return RecursiveCharacterTextSplitter(
            separators=list(_PYTHON_SEPARATORS),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    if ext in _JS_FRAMEWORK_EXTENSIONS:
        return JSFrameworkTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    language = _CODE_LANGUAGE_BY_EXT.get(ext)
    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(
            language,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def _split_pdf(
    pages: tuple[tuple[int, str], ...],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[_RawChunk]:
    """Split extracted PDF pages while preserving 1-based page numbers."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    raw_chunks: list[_RawChunk] = []
    for page_num, page_text in pages:
        if not page_text.strip():
            continue
        for item in splitter.create_documents([page_text]):
            if not item.page_content.strip():
                continue
            raw_chunks.append(
                _RawChunk(
                    content=item.page_content,
                    start_index=int(item.metadata["start_index"]),
                    page=page_num,
                )
            )
    return raw_chunks


def _update_fence_state(raw_line: str, fence: tuple[str, int] | None) -> tuple[str, int] | None:
    """Return updated `(marker_char, marker_len)` fence state after *raw_line*."""
    line = raw_line.rstrip("\r\n")
    if fence is None:
        match = _FENCE_OPEN_RE.match(line)
        if match is None:
            return None
        marker = match.group(1) or match.group(2)
        return (marker[0], len(marker))
    close_match = _FENCE_CLOSE_RE.match(line)
    if close_match is not None:
        marker = close_match.group(1)
        if marker[0] == fence[0] and len(marker) >= fence[1]:
            return None
    return fence


def _match_md_heading(raw_line: str) -> tuple[int, str] | None:
    """Parse an ATX Markdown heading (`#` to `####`) from *raw_line*."""
    line = raw_line.rstrip("\r\n")
    match = _MD_HEADING_RE.match(line)
    if match is None:
        return None
    title = line[match.end() :].rstrip(" \t")
    stripped = title.rstrip("#")
    if stripped != title and (not stripped or stripped[-1] in " \t"):
        title = stripped.rstrip(" \t")
    return (len(match.group(1)), title) if title else None


def _heading_outside_fence(
    raw_line: str,
    fence: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, tuple[int, str] | None]:
    """Advance fence state for *raw_line* and return `(next_fence, heading)`."""
    next_fence = _update_fence_state(raw_line, fence)
    if fence is not None or next_fence is not None:
        return (next_fence, None)
    return (None, _match_md_heading(raw_line))


def _should_flush_section(heading_stack: list[tuple[int, str]], level: int, *, has_body: bool) -> bool:
    """Return whether a new heading at *level* must flush the current buffered section."""
    return has_body or (bool(heading_stack) and level <= heading_stack[-1][0])


def _update_heading_stack(stack: list[tuple[int, str]], level: int, title: str) -> None:
    """Update *stack* in place for a heading at *level* with *title*."""
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


def _format_section(stack: list[tuple[int, str]]) -> str | None:
    """Join active heading titles into a breadcrumb path, or None if empty."""
    return " > ".join(title for _, title in stack) if stack else None


def _flush_markdown_section(
    sections: list[_MarkdownSection],
    buf: list[str],
    base_offset: int,
    base_line: int,
    heading_stack: list[tuple[int, str]],
) -> None:
    section_text = "".join(buf)
    if section_text.strip():
        sections.append(_MarkdownSection(section_text, base_offset, base_line, _format_section(heading_stack)))


def _split_markdown_sections(text: str) -> list[_MarkdownSection]:
    """Split Markdown into heading-scoped sections without splitting inside fenced code blocks."""
    sections: list[_MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    fence: tuple[str, int] | None = None
    buf: list[str] = []
    has_body = False
    base_offset = 0
    base_line = 1

    for line_no, match in enumerate(_MD_LINE_RE.finditer(text), start=1):
        raw_line = match.group(0)
        fence, heading = _heading_outside_fence(raw_line, fence)

        if heading is None:
            if not buf:
                base_offset = match.start()
                base_line = line_no
            buf.append(raw_line)
            has_body = has_body or bool(raw_line.strip())
            continue

        level, title = heading
        if _should_flush_section(heading_stack, level, has_body=has_body):
            _flush_markdown_section(sections, buf, base_offset, base_line, heading_stack)
            buf = []
            has_body = False
        if not buf or not heading_stack:
            buf = []
            base_offset = match.start()
            base_line = line_no
        _update_heading_stack(heading_stack, level, title)
        buf.append(raw_line)

    _flush_markdown_section(sections, buf, base_offset, base_line, heading_stack)
    return sections


def _split_markdown(text: str, *, chunk_size: int, chunk_overlap: int) -> list[_RawChunk]:
    """Two-stage fence-aware Markdown splitter."""
    splitter = RecursiveCharacterTextSplitter(
        separators=list(_MARKDOWN_SUBSPLIT_SEPARATORS),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    raw_chunks: list[_RawChunk] = []
    for sec in _split_markdown_sections(text):
        raw_chunks.extend(
            _split_with_splitter(
                sec.text,
                splitter,
                base_offset=sec.base_offset,
                base_line=sec.base_line,
                section=sec.section,
            )
        )
    return raw_chunks


def _split_json(text: str, *, chunk_size: int, chunk_overlap: int) -> list[_RawChunk]:
    """Split JSON objects and arrays structurally, falling back on invalid or deeply nested JSON."""
    try:
        parsed: Any = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return _split_generic(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not isinstance(parsed, (dict, list)):
        return _split_generic(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    min_chunk_size = min(max(chunk_size - 200, 50), chunk_size)
    splitter = RecursiveJsonSplitter(max_chunk_size=chunk_size, min_chunk_size=min_chunk_size)
    try:
        # RecursiveJsonSplitter.split_text accepts top-level lists when convert_lists=True,
        # although its upstream type annotation declares json_data as dict[str, Any].
        chunks = splitter.split_text(parsed, convert_lists=True, ensure_ascii=False)  # type: ignore[arg-type]
    except RecursionError:
        return _split_generic(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    raw_chunks = [_RawChunk(content=chunk, start_index=0) for chunk in chunks if chunk.strip()]
    return _enforce_chunk_limit(raw_chunks, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _format_csv_row(row: list[str]) -> str:
    """Serialize a parsed CSV row back to a single CSV record without a trailing newline."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(row)
    return buf.getvalue()


def _parse_csv_rows(text: str) -> list[tuple[int, int, str]]:
    """Parse *text* into `(start_line, end_line, formatted_row)` tuples."""
    rows: list[tuple[int, int, str]] = []
    reader = csv.reader(io.StringIO(text, newline=""))
    while True:
        prev_line = reader.line_num
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            rows.append((prev_line + 1, reader.line_num, _format_csv_row(row)))
    return rows


def _csv_line_starts(text: str) -> list[int]:
    """Compute character offsets for each 1-based line as iterated by `io.StringIO(..., newline='')`."""
    starts: list[int] = []
    pos = 0
    for raw_line in io.StringIO(text, newline=""):
        starts.append(pos)
        pos += len(raw_line)
    return starts


def _split_csv(text: str, *, chunk_size: int, chunk_overlap: int) -> list[_RawChunk]:
    """Split CSV into header-preserving row batches with 1-based line spans."""
    try:
        rows = _parse_csv_rows(text)
    except csv.Error:
        return _split_generic(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not rows:
        return []

    line_starts = _csv_line_starts(text)
    header_start, header_end, header_text = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        return [
            _RawChunk(
                content=header_text,
                start_index=line_starts[header_start - 1],
                start_line=header_start,
                end_line=header_end,
            )
        ]

    raw_chunks: list[_RawChunk] = []
    current_lines: list[str] = [header_text]
    current_len = len(header_text)
    batch_start: int | None = None
    batch_end: int | None = None

    for row_start, row_end, row_text in data_rows:
        added_len = 1 + len(row_text)
        if batch_start is not None and current_len + added_len > chunk_size:
            raw_chunks.append(
                _RawChunk(
                    content="\n".join(current_lines),
                    start_index=line_starts[batch_start - 1],
                    start_line=batch_start,
                    end_line=batch_end,
                )
            )
            current_lines = [header_text]
            current_len = len(header_text)
            batch_start = None
            batch_end = None

        current_lines.append(row_text)
        current_len += added_len
        if batch_start is None:
            batch_start = row_start
        batch_end = row_end

    if batch_start is not None:
        raw_chunks.append(
            _RawChunk(
                content="\n".join(current_lines),
                start_index=line_starts[batch_start - 1],
                start_line=batch_start,
                end_line=batch_end,
            )
        )
    return raw_chunks


def _normalize_html_text(parts: list[str]) -> str:
    """Collapse whitespace within each line and drop empty lines."""
    lines = [" ".join(line.split()) for line in "".join(parts).splitlines()]
    return "\n".join(line for line in lines if line)


class _HTMLSectionParser(HTMLParser):
    """Extract clean text sections grouped by `<h1>`–`<h3>` headings while skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._heading_level: int | None = None
        self._heading_parts: list[str] = []
        self._heading_stack: list[tuple[int, str]] = []
        self._body_parts: list[str] = []
        self._has_body = False
        self.sections: list[tuple[str | None, str]] = []

    def _finalize_heading(self) -> None:
        if self._heading_level is None:
            return
        title = " ".join("".join(self._heading_parts).split())
        level = self._heading_level
        self._heading_level = None
        self._heading_parts = []
        if title:
            _update_heading_stack(self._heading_stack, level, title)
            self._body_parts.append(f"\n{title}\n")

    def flush(self) -> None:
        self._finalize_heading()
        cleaned = _normalize_html_text(self._body_parts)
        if cleaned:
            self.sections.append((_format_section(self._heading_stack), cleaned))
        self._body_parts = []
        self._has_body = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        level = _HTML_HEADING_LEVELS.get(tag)
        if level is not None:
            self._finalize_heading()
            if self._has_body or (self._heading_stack and level <= self._heading_stack[-1][0]):
                self.flush()
            self._heading_level = level
            self._heading_parts = []
            return
        if tag in _HTML_BLOCK_TAGS:
            self._finalize_heading()
            self._body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if tag in _HTML_HEADING_LEVELS and self._heading_level is not None:
            self._finalize_heading()
            return
        if tag in _HTML_BLOCK_TAGS:
            self._body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._heading_level is not None:
            self._heading_parts.append(data)
            return
        self._body_parts.append(data)
        if data.strip():
            self._has_body = True


def _split_html(text: str, *, chunk_size: int, chunk_overlap: int) -> list[_RawChunk]:
    """Extract clean heading-scoped sections from HTML and sub-split each section."""
    parser = _HTMLSectionParser()
    parser.feed(text)
    parser.close()
    parser.flush()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    raw_chunks: list[_RawChunk] = []
    for section, section_text in parser.sections:
        for item in splitter.create_documents([section_text]):
            if not item.page_content.strip():
                continue
            raw_chunks.append(
                _RawChunk(
                    content=item.page_content,
                    start_index=int(item.metadata["start_index"]),
                    section=section,
                )
            )
    return raw_chunks


def split_document(
    doc: LoadedDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    """Split *doc* into structure-aware chunks with location metadata."""
    if doc.pages is not None:
        return _finalize_chunks(_split_pdf(doc.pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap))

    text = doc.text
    if text is None or not text.strip():
        return []

    if doc.ext == ".md":
        raw_chunks = _split_markdown(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif doc.ext == ".json":
        raw_chunks = _split_json(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif doc.ext == ".csv":
        raw_chunks = _split_csv(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif doc.ext == ".html":
        raw_chunks = _split_html(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        splitter = _build_text_splitter(doc.ext, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        raw_chunks = _split_with_splitter(text, splitter)
        if doc.ext in _JS_FRAMEWORK_EXTENSIONS:
            raw_chunks = _enforce_chunk_limit(raw_chunks, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    return _finalize_chunks(raw_chunks)


__all__ = ["split_document"]
