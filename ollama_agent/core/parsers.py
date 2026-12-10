"""Streaming chunk parsers for LangChain events."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessageChunk

_SPECIAL_CHAR_RE = re.compile(r"[`<\n]")
_CODE_SPECIAL_RE = re.compile(r"[`\n]")
_MIN_FENCE_TICKS = 3


def streaming_text(content: object) -> str:
    """Extract text from a streaming chunk."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return ""


def streaming_reasoning(additional_kwargs: dict[str, Any]) -> str:
    """Extract reasoning text from a streaming chunk."""
    if "reasoning_content" in additional_kwargs and isinstance(additional_kwargs["reasoning_content"], str):
        return additional_kwargs["reasoning_content"]
    return ""


class ThinkTagParser:
    """Parser tracking <think> and </think> tags in streaming text outside Markdown code."""

    def __init__(self) -> None:
        self.in_think: bool = False
        self._buffer: str = ""
        self._fence_len: int = 0
        self._inline_ticks: int = 0
        self._line_start: bool = True

    def _reset_code_state(self) -> None:
        self._fence_len = 0
        self._inline_ticks = 0
        self._line_start = True

    @property
    def _in_code(self) -> bool:
        return self._fence_len > 0 or self._inline_ticks > 0

    def _consume_fence_close(self, text: str, start: int, end: int, *, at_line_start: bool) -> int | None:
        if not at_line_start or end - start < self._fence_len:
            return end
        rest_end = end
        while rest_end < len(text) and text[rest_end] in " \t\r":
            rest_end += 1
        if rest_end == len(text):
            self._buffer = text[start:]
            return None
        if text[rest_end] == "\n":
            self._fence_len = 0
        return end

    def _open_code(self, text: str, start: int, end: int, count: int, *, at_line_start: bool) -> int | None:
        if not at_line_start or count < _MIN_FENCE_TICKS:
            self._inline_ticks = count
            return end
        newline_pos = text.find("\n", end)
        line_rest = text[end:] if newline_pos == -1 else text[end:newline_pos]
        if "`" in line_rest:
            self._inline_ticks = count
            return end
        if newline_pos == -1:
            self._buffer = text[start:]
            return None
        self._fence_len = count
        return end

    def _handle_backticks(self, text: str, start: int) -> int | None:
        end = start
        while end < len(text) and text[end] == "`":
            end += 1
        if end == len(text):
            self._buffer = text[start:]
            return None

        count = end - start
        at_line_start = self._line_start

        if self._fence_len > 0:
            next_pos = self._consume_fence_close(text, start, end, at_line_start=at_line_start)
        elif self._inline_ticks > 0:
            if count == self._inline_ticks:
                self._inline_ticks = 0
            next_pos = end
        else:
            next_pos = self._open_code(text, start, end, count, at_line_start=at_line_start)

        if next_pos is not None:
            self._line_start = False
        return next_pos

    def _handle_lt(self, text: str, pos: int, out: list[str], deltas: list[tuple[str, str]]) -> int | None:
        tag = "</think>" if self.in_think else "<think>"
        if text.startswith(tag, pos):
            if out:
                deltas.append(("reasoning" if self.in_think else "text", "".join(out)))
                out.clear()
            self.in_think = not self.in_think
            self._line_start = True
            return pos + len(tag)
        if tag.startswith(text[pos:]):
            self._buffer = text[pos:]
            return None
        out.append("<")
        self._line_start = False
        return pos + 1

    def _append_plain(self, chunk: str, out: list[str]) -> None:
        if not chunk:
            return
        out.append(chunk)
        if self._line_start and chunk.strip(" \t\r"):
            self._line_start = False

    def _consume_token(self, text: str, pos: int, out: list[str], deltas: list[tuple[str, str]]) -> int | None:
        ch = text[pos]
        if ch == "\n":
            if self._line_start:
                # CommonMark inline code spans never cross a blank line.
                self._inline_ticks = 0
            out.append("\n")
            self._line_start = True
            return pos + 1
        if ch == "`":
            next_pos = self._handle_backticks(text, pos)
            if next_pos is not None:
                out.append(text[pos:next_pos])
            return next_pos
        return self._handle_lt(text, pos, out, deltas)

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Feed incoming text and return parsed segments."""
        text = self._buffer + text
        self._buffer = ""
        deltas: list[tuple[str, str]] = []
        out: list[str] = []
        pos = 0
        length = len(text)

        while pos < length:
            regex = _CODE_SPECIAL_RE if self._in_code else _SPECIAL_CHAR_RE
            match = regex.search(text, pos)
            if match is None:
                self._append_plain(text[pos:], out)
                break
            start = match.start()
            self._append_plain(text[pos:start], out)
            next_pos = self._consume_token(text, start, out, deltas)
            if next_pos is None:
                break
            pos = next_pos

        if out:
            deltas.append(("reasoning" if self.in_think else "text", "".join(out)))

        return deltas

    def flush(self, *, hide_reasoning: bool) -> list[dict[str, Any]]:
        """Flush pending buffer as delta event and reset parser state."""
        buf, was_in_think = self._buffer, self.in_think
        self._buffer = ""
        self.in_think = False
        self._reset_code_state()
        if buf and not (was_in_think and hide_reasoning):
            kind = "reasoning" if was_in_think else "text"
            return [{"type": f"{kind}_delta", "content": buf}]
        return []

    def process_chunk(self, chunk: AIMessageChunk, *, hide_reasoning: bool) -> list[dict[str, Any]]:
        """Convert incoming chunk into delta events.

        A single chunk may carry *both* ``reasoning_content`` and ``content`` (Ollama
        emits them together for interleaved-thinking models), so the two must be
        emitted independently instead of returning early on reasoning.
        """
        if chunk.type not in ("ai", "AIMessageChunk"):
            return []

        events: list[dict[str, Any]] = []

        reasoning = streaming_reasoning(chunk.additional_kwargs)
        if reasoning and not hide_reasoning:
            events.append({"type": "reasoning_delta", "content": reasoning})

        text = streaming_text(chunk.content)
        if text:
            events.extend(
                {"type": f"{kind}_delta", "content": delta}
                for kind, delta in self.feed(text)
                if not (hide_reasoning and kind == "reasoning")
            )

        return events
