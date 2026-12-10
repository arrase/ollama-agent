"""Core logic for parsing, resolving, and injecting file context from @-mentions."""

from __future__ import annotations

import base64
import codecs
import mimetypes
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse
from urllib.request import url2pathname

from ..i18n import _


class PromptProcessingError(Exception):
    """Exception raised when prompt processing fails."""


class ContextLimitExceededError(PromptProcessingError):
    """Raised when context limits are exceeded."""


class ResolvedContext(NamedTuple):
    """Context data resolved from files or directories."""

    text_contents: dict[Path, str]
    attachments: list[dict[str, Any]]
    warnings: list[str]
    total_size: int


_MULTIMODAL_KINDS: dict[str, set[str]] = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif"},
    "audio": {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".aiff"},
    "video": {".mp4", ".mpeg", ".mov", ".avi", ".flv", ".mpg", ".webm", ".wmv", ".3gpp"},
    "file": {".pdf", ".ppt", ".pptx"},
}

_MIME_FALLBACKS: dict[str, str] = {
    "image": "image/png",
    "video": "video/mp4",
    "audio": "audio/mpeg",
    "file": "application/pdf",
}

_IGNORED_DIRS: frozenset[str] = frozenset(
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
    }
)

_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

_MENTION_RE = re.compile(r"(?:^|(?<=[\s\(\[\{<]))@(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'\(\)\[\]\{\}<>,;]+))")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


@dataclass(slots=True)
class _MentionState:
    resolved_base: Path
    max_file_size: int = 1024 * 1024
    max_files: int = 100
    max_total_size: int = 10 * 1024 * 1024
    allow_traversal: bool = True
    seen_files: set[Path] = field(default_factory=set)
    text_contents: dict[Path, str] = field(default_factory=dict)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total_size: int = 0
    initial_count: int = 0

    @property
    def file_count(self) -> int:
        return self.initial_count + len(self.text_contents) + len(self.attachments)


def classify_multimodal_file(file_path: Path) -> str | None:
    """Classify file into image, video, audio, or file, or None for text."""
    suffix = file_path.suffix.lower()
    for kind, extensions in _MULTIMODAL_KINDS.items():
        if suffix in extensions:
            return kind
    return None


def get_file_type(file_path: Path) -> str | None:
    """Guess file MIME type."""
    return mimetypes.guess_type(str(file_path))[0]


def _detect_bom_encoding(sample: bytes) -> str | None:
    for bom, encoding in _BOM_ENCODINGS:
        if sample.startswith(bom):
            return encoding
    return None


def is_binary_file(file_path: Path) -> bool:
    """Return True if file contains null bytes in the first 1024 bytes (excluding UTF-16/32 BOMs)."""
    with file_path.open("rb") as f:
        sample = f.read(1024)
    if _detect_bom_encoding(sample) is not None:
        return False
    return b"\x00" in sample


def _check_file_size(file_path: Path, max_file_size: int) -> int:
    """Return file size in bytes, raising PromptProcessingError if it exceeds max_file_size."""
    size = file_path.stat().st_size
    if size > max_file_size:
        raise PromptProcessingError(
            _(
                "File too large: {file_path} ({file_size} bytes, limit is {max_file_size} bytes)",
                file_path=file_path,
                file_size=size,
                max_file_size=max_file_size,
            )
        )
    return size


def read_file_content(file_path: Path) -> str:
    """Read file content as text, rejecting binary files."""
    with file_path.open("rb") as f:
        sample = f.read(1024)
    bom_encoding = _detect_bom_encoding(sample)
    if bom_encoding is None and b"\x00" in sample:
        raise PromptProcessingError(_("Cannot read binary file as text: {file_path}", file_path=file_path))
    return file_path.read_text(encoding=bom_encoding or "utf-8", errors="replace")


def read_binary_file_b64(file_path: Path) -> str:
    """Read binary file content and return as base64 string."""
    return base64.b64encode(file_path.read_bytes()).decode("utf-8")


def _load_validated_file(file_path: Path, state: _MentionState) -> None:
    """Validate size and load file into *state*, updating total_size."""
    size = _check_file_size(file_path, state.max_file_size)
    if state.total_size + size > state.max_total_size:
        raise ContextLimitExceededError(
            _("Total context size limit of {max_total_size} bytes exceeded.", max_total_size=state.max_total_size)
        )
    kind = classify_multimodal_file(file_path)
    if kind:
        b64_data = read_binary_file_b64(file_path)
        mime = get_file_type(file_path) or _MIME_FALLBACKS[kind]
        state.attachments.append({"type": kind, "base64": b64_data, "mime_type": mime})
    else:
        state.text_contents[file_path] = read_file_content(file_path)
    state.total_size += size


def _resolve_single_file(target_path: Path, state: _MentionState) -> None:
    """Resolve a single file into *state*."""
    resolved_file = target_path.resolve()
    if resolved_file in state.seen_files:
        return
    if state.file_count >= state.max_files:
        raise ContextLimitExceededError(_("Mentions limit exceeded: max {max_files} files.", max_files=state.max_files))
    _load_validated_file(target_path, state)
    state.seen_files.add(resolved_file)


def _iter_directory_files(target_path: Path) -> Iterator[Path]:
    for root, dirs, files in os.walk(target_path):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
        root_path = Path(root)
        for filename in sorted(files):
            yield root_path / filename


def _resolve_directory(target_path: Path, state: _MentionState) -> None:
    """Resolve files in a directory into *state*."""
    for file_path in _iter_directory_files(target_path):
        try:
            if not file_path.is_file():
                continue

            resolved_file = file_path.resolve()
            if not state.allow_traversal and not resolved_file.is_relative_to(state.resolved_base):
                state.warnings.append(
                    _("Access to path outside working directory is not allowed: '{path_str}'", path_str=file_path)
                )
                continue

            if resolved_file in state.seen_files:
                continue

            if state.file_count >= state.max_files:
                state.warnings.append(_("Mentions limit exceeded: max {max_files} files.", max_files=state.max_files))
                break

            _load_validated_file(file_path, state)
            state.seen_files.add(resolved_file)
        except ContextLimitExceededError as exc:
            state.warnings.append(str(exc))
            break
        except (OSError, PromptProcessingError) as exc:
            state.warnings.append(str(exc))


def resolve_context_files(
    target_path: Path,
    max_file_size: int = 1024 * 1024,
    max_files: int = 100,
    max_total_size: int = 10 * 1024 * 1024,
    *,
    initial_count: int = 0,
    initial_size: int = 0,
    seen_files: set[Path] | None = None,
    resolved_base: Path | None = None,
    allow_traversal: bool = True,
) -> ResolvedContext:
    """Resolve a target file or directory into context data."""
    state = _MentionState(
        resolved_base=resolved_base if resolved_base is not None else target_path.resolve(),
        max_file_size=max_file_size,
        max_files=max_files,
        max_total_size=max_total_size,
        allow_traversal=allow_traversal,
        seen_files=seen_files if seen_files is not None else set(),
        total_size=initial_size,
        initial_count=initial_count,
    )
    if target_path.is_file():
        _resolve_single_file(target_path, state)
    else:
        _resolve_directory(target_path, state)

    return ResolvedContext(
        state.text_contents,
        state.attachments,
        list(dict.fromkeys(state.warnings)),
        state.total_size - initial_size,
    )


def _extract_mention_path(match: re.Match[str]) -> tuple[str, int, bool]:
    """Extract path string, handling unquoted punctuation stripping, and end index."""
    q1, q2, unquoted = match.groups()
    if q1 is not None:
        return q1, match.end(), True
    if q2 is not None:
        return q2, match.end(), True

    path_str = unquoted
    end = match.end()
    while path_str and path_str[-1] in ".,?:;!":
        if (
            path_str in (".", "..")
            or path_str.endswith(("/..", "\\..", "/.", "\\."))
            or re.match(r"^[a-zA-Z]:$", path_str)
        ):
            break
        path_str = path_str[:-1]
        end -= 1
    return path_str, end, False


def _parse_file_uri(path_str: str) -> str:
    parsed = urlparse(path_str)
    if not parsed.path or (parsed.netloc and parsed.netloc.lower() != "localhost"):
        raise PromptProcessingError(_("File or directory not found: '{path_str}'", path_str=path_str))
    return url2pathname(parsed.path)


def _is_explicit_path(path_str: str) -> bool:
    return path_str.startswith(("./", "../", ".\\", "..\\", "/", "\\", "~/", "~\\", "file:")) or bool(
        _WINDOWS_DRIVE_RE.match(path_str)
    )


def _resolve_mention_target(
    path_str: str,
    resolved_base: Path,
    *,
    allow_traversal: bool,
    is_quoted: bool,
) -> Path | None:
    """Resolve mention target path string to an existing Path or None."""
    if not path_str:
        return None

    target = _parse_file_uri(path_str) if path_str.startswith(("file://", "file:")) else path_str
    try:
        expanded = Path(target).expanduser()
    except RuntimeError as exc:
        # expanduser() raises RuntimeError when the home directory cannot be determined.
        raise PromptProcessingError(
            _("Cannot expand home directory in path '{path_str}': {exc}", path_str=path_str, exc=exc)
        ) from exc
    path = (resolved_base / expanded).resolve()

    if not allow_traversal and not path.is_relative_to(resolved_base):
        raise PromptProcessingError(
            _("Access to path outside working directory is not allowed: '{path_str}'", path_str=path_str)
        )

    if not path.exists():
        if is_quoted or _is_explicit_path(path_str):
            raise PromptProcessingError(_("File or directory not found: '{path_str}'", path_str=path_str))
        return None

    return path


def _context_path(path: Path, base: Path) -> str:
    return (path.relative_to(base) if path.is_relative_to(base) else path).as_posix()


def process_prompt_mentions(
    prompt: str,
    max_file_size: int = 1024 * 1024,
    max_files: int = 100,
    max_total_size: int = 10 * 1024 * 1024,
    *,
    allow_traversal: bool = True,
    base_dir: Path = Path(),
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Resolve file @-mentions in prompt, returning updated prompt, attachments, and warnings."""
    resolved_base = base_dir.resolve()
    state = _MentionState(
        resolved_base=resolved_base,
        max_file_size=max_file_size,
        max_files=max_files,
        max_total_size=max_total_size,
        allow_traversal=allow_traversal,
    )
    resolved_targets: set[Path] = set()
    replacements: list[tuple[int, int, str]] = []

    for match in _MENTION_RE.finditer(prompt):
        path_str, end, is_quoted = _extract_mention_path(match)
        path = _resolve_mention_target(
            path_str,
            resolved_base,
            allow_traversal=allow_traversal,
            is_quoted=is_quoted,
        )
        if path is None:
            continue

        if path.is_file() and (kind := classify_multimodal_file(path)):
            replacements.append((match.start(), end, f"[{kind}: {path_str}]"))

        if path in resolved_targets or path in state.seen_files:
            continue
        resolved_targets.add(path)

        if path.is_file():
            _resolve_single_file(path, state)
        else:
            _resolve_directory(path, state)

    for start, end, rep in sorted(replacements, key=lambda x: x[0], reverse=True):
        prompt = prompt[:start] + rep + prompt[end:]

    if state.text_contents:
        blocks = [
            f'<context_file path="{_context_path(p, resolved_base)}">\n{c}\n</context_file>'
            for p, c in sorted(state.text_contents.items())
        ]
        prompt = f"{prompt}\n\n--- Attached Context ---\n" + "\n\n".join(blocks) + "\n--- End of Attached Context ---"

    return prompt, state.attachments, list(dict.fromkeys(state.warnings))
