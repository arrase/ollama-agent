from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from langchain_core.messages import AIMessageChunk

from ollama_agent.core.parsers import (
    ThinkTagParser,
    streaming_reasoning,
    streaming_text,
)


class TestStreamingParsers(unittest.TestCase):
    """Unit tests for streaming chunk text and reasoning parsers."""

    def test_streaming_text_string(self) -> None:
        assert streaming_text("hello") == "hello"
        assert streaming_text("") == ""

    def test_streaming_text_list_payload(self) -> None:
        payload = [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "World!"},
            {"type": "image", "data": "..."},
        ]
        assert streaming_text(payload) == "Hello World!"

    def test_streaming_reasoning_from_additional_kwargs(self) -> None:
        kwargs = {"reasoning_content": "Thinking step by step"}
        assert streaming_reasoning(kwargs) == "Thinking step by step"

    def test_streaming_reasoning_empty(self) -> None:
        assert streaming_reasoning({}) == ""

    def test_streaming_text_edge_cases(self) -> None:
        assert streaming_text(None) == ""
        assert streaming_text(123) == ""
        assert streaming_text(["foo", "bar"]) == "foobar"
        assert streaming_text(["Hello ", {"type": "text", "text": "world"}, {"type": "image", "data": "..."}]) == (
            "Hello world"
        )
        assert streaming_text([{"text": "foo"}]) == ""
        assert streaming_text([{"type": "text"}]) == ""

    def test_streaming_reasoning_edge_cases(self) -> None:
        assert streaming_reasoning({"reasoning_content": 123}) == ""
        assert streaming_reasoning({"reasoning_content": "step 1"}) == "step 1"

    def test_think_tag_parser_chunk_splits(self) -> None:
        parser = ThinkTagParser()
        deltas1 = parser.feed("Hello <th")
        assert deltas1 == [("text", "Hello ")]

        deltas2 = parser.feed("ink>I am thinking...</th")
        assert deltas2 == [("reasoning", "I am thinking...")]

        deltas3 = parser.feed("ink>Result: 42")
        assert deltas3 == [("text", "Result: 42")]

    def test_think_tag_parser_non_tag_brackets(self) -> None:
        parser = ThinkTagParser()
        deltas1 = parser.feed("If x <")
        assert deltas1 == [("text", "If x ")]

        deltas2 = parser.feed(" 5 then True")
        assert deltas2 == [("text", "< 5 then True")]

    def test_think_tag_parser_process_chunk(self) -> None:
        parser = ThinkTagParser()
        chunk1 = MagicMock(type="ai", content="<think>Deep thought</think>Answer", additional_kwargs={})
        events = parser.process_chunk(chunk1, hide_reasoning=False)
        assert events == [
            {"type": "reasoning_delta", "content": "Deep thought"},
            {"type": "text_delta", "content": "Answer"},
        ]

    def test_think_tag_parser_hide_reasoning(self) -> None:
        parser = ThinkTagParser()
        chunk = MagicMock(type="ai", content="<think>Secret</think>Public", additional_kwargs={})
        events = parser.process_chunk(chunk, hide_reasoning=True)
        assert events == [{"type": "text_delta", "content": "Public"}]

    def test_thinking_and_content_in_one_chunk(self) -> None:
        parser = ThinkTagParser()
        chunk = AIMessageChunk(
            content="answer",
            additional_kwargs={"reasoning_content": "thought"},
        )
        events = parser.process_chunk(chunk, hide_reasoning=False)
        assert events == [
            {"type": "reasoning_delta", "content": "thought"},
            {"type": "text_delta", "content": "answer"},
        ]

    def test_hide_reasoning_keeps_text(self) -> None:
        parser = ThinkTagParser()
        chunk = AIMessageChunk(
            content="visible",
            additional_kwargs={"reasoning_content": "secret"},
        )
        events = parser.process_chunk(chunk, hide_reasoning=True)
        assert events == [{"type": "text_delta", "content": "visible"}]

    def test_hidden_reasoning_does_not_desync_the_think_buffer(self) -> None:
        parser = ThinkTagParser()
        c1 = AIMessageChunk(content="<think>secret </th")
        c2 = AIMessageChunk(content="ink>visible")
        events1 = parser.process_chunk(c1, hide_reasoning=True)
        assert events1 == []
        events2 = parser.process_chunk(c2, hide_reasoning=True)
        assert events2 == [{"type": "text_delta", "content": "visible"}]

        parser2 = ThinkTagParser()
        trailing_events = parser2.process_chunk(AIMessageChunk(content="<think>trailing </th"), hide_reasoning=True)
        assert trailing_events == []
        flushed = parser2.flush(hide_reasoning=True)
        assert flushed == []

    def test_think_tag_parser_flush(self) -> None:
        parser = ThinkTagParser()
        parser.feed("Trailing text <th")
        flushed = parser.flush(hide_reasoning=False)
        assert flushed == [{"type": "text_delta", "content": "<th"}]

    def test_think_tag_parser_flush_resets_unclosed_think_between_turns(self) -> None:
        parser = ThinkTagParser()
        initial_events = parser.process_chunk(AIMessageChunk(content="<think>unclosed reasoning"), hide_reasoning=True)
        assert initial_events == []
        assert parser.in_think is True
        flushed = parser.flush(hide_reasoning=True)
        assert flushed == []
        assert parser.in_think is False

        next_events = parser.process_chunk(AIMessageChunk(content="Visible answer"), hide_reasoning=True)
        assert next_events == [{"type": "text_delta", "content": "Visible answer"}]

    def test_think_tag_parser_ignores_tags_in_inline_code(self) -> None:
        parser = ThinkTagParser()
        text = "Use `<think>` and `</think>` or ``<think>`` safely. <think>real</think>Done"
        deltas = parser.feed(text)
        assert deltas == [
            ("text", "Use `<think>` and `</think>` or ``<think>`` safely. "),
            ("reasoning", "real"),
            ("text", "Done"),
        ]

    def test_think_tag_parser_ignores_tags_in_fenced_code_blocks(self) -> None:
        parser = ThinkTagParser()
        text = "```xml\n<think>example</think>\n```\n<think>real thought</think>Answer"
        deltas = parser.feed(text)
        assert deltas == [
            ("text", "```xml\n<think>example</think>\n```\n"),
            ("reasoning", "real thought"),
            ("text", "Answer"),
        ]

    def test_think_tag_parser_ignores_close_tag_in_code_inside_think(self) -> None:
        parser = ThinkTagParser()
        text = "<think>Avoid outputting `</think>` early.\n```xml\n</think>\n```\nStill thinking</think>Final"
        deltas = parser.feed(text)
        assert deltas == [
            ("reasoning", "Avoid outputting `</think>` early.\n```xml\n</think>\n```\nStill thinking"),
            ("text", "Final"),
        ]

    def test_think_tag_parser_chunk_splits_around_code_fences(self) -> None:
        parser = ThinkTagParser()
        chunks = [
            "``",
            "`xml\n<th",
            "ink>demo</think>\n``",
            "`\n<th",
            "ink>real</think>ok",
        ]
        collected: list[tuple[str, str]] = []
        for chunk in chunks:
            collected.extend(parser.feed(chunk))
        merged: list[tuple[str, str]] = []
        for kind, content in collected:
            if merged and merged[-1][0] == kind:
                merged[-1] = (kind, merged[-1][1] + content)
            else:
                merged.append((kind, content))
        assert merged == [
            ("text", "```xml\n<think>demo</think>\n```\n"),
            ("reasoning", "real"),
            ("text", "ok"),
        ]

    def test_think_tag_parser_unclosed_inline_backtick_resets_on_blank_line(self) -> None:
        parser = ThinkTagParser()
        deltas = parser.feed("Stray `tick\n\n<think>recovered</think>ok")
        assert deltas == [
            ("text", "Stray `tick\n\n"),
            ("reasoning", "recovered"),
            ("text", "ok"),
        ]

    def test_think_tag_parser_process_chunk_empty_text(self) -> None:
        parser = ThinkTagParser()
        chunk_empty = MagicMock(type="ai", content="", additional_kwargs={})
        empty_events = parser.process_chunk(chunk_empty, hide_reasoning=False)
        assert empty_events == []

        chunk_tool = MagicMock(type="tool", content="call", additional_kwargs={})
        tool_events = parser.process_chunk(chunk_tool, hide_reasoning=False)
        assert tool_events == []

    def test_think_tag_parser_one_char_streaming_invariance_and_crlf(self) -> None:
        def _parse_merged(chunks: list[str]) -> list[tuple[str, str]]:
            parser = ThinkTagParser()
            collected: list[tuple[str, str]] = []
            for chunk in chunks:
                collected.extend(parser.feed(chunk))
            for ev in parser.flush(hide_reasoning=False):
                kind = "reasoning" if ev["type"] == "reasoning_delta" else "text"
                collected.append((kind, ev["content"]))
            merged: list[tuple[str, str]] = []
            for kind, content in collected:
                if merged and merged[-1][0] == kind:
                    merged[-1] = (kind, merged[-1][1] + content)
                else:
                    merged.append((kind, content))
            return merged

        samples = [
            # CORE-05: closing fence with trailing whitespace split across chunks
            (
                "```xml\n<think>demo</think>\n```   \n<think>real</think>ok",
                [
                    ("text", "```xml\n<think>demo</think>\n```   \n"),
                    ("reasoning", "real"),
                    ("text", "ok"),
                ],
            ),
            # CORE-06: inline triple-backtick span at line start
            (
                "```<think>```<think>real</think>done",
                [
                    ("text", "```<think>```"),
                    ("reasoning", "real"),
                    ("text", "done"),
                ],
            ),
            # CORE-07: CRLF fenced code block and CRLF blank line resetting stray backtick
            (
                "```xml\r\n<think>demo</think>\r\n``` \r\n<think>real</think>ok",
                [
                    ("text", "```xml\r\n<think>demo</think>\r\n``` \r\n"),
                    ("reasoning", "real"),
                    ("text", "ok"),
                ],
            ),
            (
                "Stray `tick\r\n\r\n<think>recovered</think>ok",
                [
                    ("text", "Stray `tick\r\n\r\n"),
                    ("reasoning", "recovered"),
                    ("text", "ok"),
                ],
            ),
        ]

        for sample, expected in samples:
            with self.subTest(sample=sample):
                assert _parse_merged([sample]) == expected
                assert _parse_merged(list(sample)) == expected


if __name__ == "__main__":
    unittest.main()
