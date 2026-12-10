from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jinja2.sandbox
import pytest

from ollama_agent.core import (
    extract_text,
    is_pinned_skill_message,
    render_prompt_template,
    summarize_tool_args,
)
from ollama_agent.core.common import (
    QUICK_PREVIEW_LIMIT,
    atomic_write_text,
    shorten,
    validate_identifier,
)
from ollama_agent.i18n import set_locale
from ollama_agent.interfaces.commands.registry import (
    CMD_CONTEXT,
    CMD_EFFORT,
    CMD_MCP,
    CMD_MODEL,
    CMD_QUEUE,
    CMD_SESSION,
    IMMEDIATE_COMMANDS,
    NO_ARG_COMMANDS,
    get_root_commands,
    get_subcommands,
    is_immediate_command,
)


class TestCommonUtilities(unittest.TestCase):
    """Unit tests for shared core utility functions."""

    def test_extract_text_from_string(self) -> None:
        assert extract_text("hello world") == "hello world"

    def test_extract_text_from_list_of_strings(self) -> None:
        assert extract_text(["hello", "world"]) == "hello world"

    def test_extract_text_from_nested_dicts(self) -> None:
        payload = [{"text": "part 1"}, {"content": "part 2"}]
        assert extract_text(payload) == "part 1 part 2"

    def test_extract_text_from_tuple_of_strings(self) -> None:
        assert extract_text(("hello", "world")) == "hello world"

    def test_extract_text_none_returns_empty(self) -> None:
        assert extract_text(None) == ""

    def test_extract_text_unknown_types_raise_type_error(self) -> None:
        for unknown in (123, 4.5, object()):
            with self.subTest(value=unknown), pytest.raises(TypeError):
                extract_text(unknown)

    def test_extract_text_dict_without_text_returns_empty(self) -> None:
        assert extract_text({"foo": "bar"}) == ""
        assert extract_text({"type": "image", "base64": "abc"}) == ""

    def test_mixed_blocks_keep_the_text(self) -> None:
        blocks = [
            {"type": "text", "text": "Hello"},
            {"type": "image", "base64": "deadbeef", "mime_type": "image/png"},
            {"type": "text", "text": "world"},
        ]
        assert extract_text(blocks) == "Hello world"

    def test_shorten_collapses_and_truncates(self) -> None:
        assert shorten("line1\nline2") == "line1 line2"
        assert shorten("a\r\nb\rc\nd") == "a b c d"
        long_text = "a" * (QUICK_PREVIEW_LIMIT + 10)
        shortened = shorten(long_text)
        assert len(shortened) == QUICK_PREVIEW_LIMIT
        assert shortened.endswith("...")

    def test_render_prompt_template_preserves_characters_and_blocks_ssti(self) -> None:
        raw = "<tag attr='1' & \"2\">"
        rendered = render_prompt_template("Literal <>&'\" and {{ value }}", {"value": raw})
        assert rendered == f"Literal <>&'\" and {raw}"

        with pytest.raises(jinja2.sandbox.SecurityError):
            render_prompt_template("{{ cycler.__init__.__globals__ }}", {})

    def test_summarize_tool_args_primary_keys(self) -> None:
        assert summarize_tool_args("execute", {"command": "pytest -q"}) == "pytest -q"
        assert summarize_tool_args("write_file", {"file_path": "/app/main.py", "content": "print(1)"}) == "/app/main.py"
        assert summarize_tool_args("read_file", {"file_path": "README.md", "offset": 0}) == "README.md"
        assert summarize_tool_args("ls", {"path": "/workspace/src"}) == "/workspace/src"
        assert summarize_tool_args("rag_search", {"query": "streaming architecture", "top_k": 5}) == (
            "streaming architecture"
        )
        assert summarize_tool_args("fetch_url", {"url": "https://example.com"}) == "https://example.com"
        assert summarize_tool_args("ask_user", {"question": "Which env?"}) == "Which env?"
        assert summarize_tool_args("web_search", {"q": "python asyncio"}) == "python asyncio"
        assert summarize_tool_args("session_tool", {"session_id": "sess-42"}) == "sess-42"
        assert summarize_tool_args("named_tool", {"name": "alpha"}) == "alpha"

    def test_summarize_tool_args_glob_and_grep(self) -> None:
        assert summarize_tool_args("glob", {"pattern": "**/*.py", "path": "ollama_agent"}) == "**/*.py (ollama_agent)"
        assert summarize_tool_args("glob", {"pattern": "**/*.py", "path": "."}) == "**/*.py"
        assert summarize_tool_args("glob", {"pattern": "**/*.py"}) == "**/*.py"
        assert summarize_tool_args("grep", {"pattern": "TODO", "path": "tests"}) == "TODO (tests)"
        assert summarize_tool_args("grep", {"pattern": "TODO", "path": "."}) == "TODO"
        assert summarize_tool_args("grep", {"pattern": "TODO"}) == "TODO"
        assert summarize_tool_args("glob", {"pattern": "*.md", "path": "   "}) == "*.md"
        assert summarize_tool_args("grep", {"pattern": 404, "path": "logs"}) == "404 (logs)"
        assert summarize_tool_args("glob", {"path": "src"}) == "src"

    def test_summarize_tool_args_task_skips_subagent_type(self) -> None:
        assert (
            summarize_tool_args("task", {"subagent_type": "reviewer", "description": "Audit auth flow"})
            == "Audit auth flow"
        )
        assert summarize_tool_args("task", {"subagent_type": "reviewer"}) == ""
        assert (
            summarize_tool_args("task", {"subagent_type": "reviewer", "prompt": "Check tests"}) == "prompt=Check tests"
        )

    def test_summarize_tool_args_fallback_and_non_scalars(self) -> None:
        assert summarize_tool_args("execute", {}) == ""
        assert summarize_tool_args("mcp_github", {"repo": "ollama-agent", "limit": 10}) == "repo=ollama-agent"
        assert summarize_tool_args("mcp_github", {"offset": 0}) == "offset=0"
        assert summarize_tool_args("mcp_github", {"threshold": 0.75}) == "threshold=0.75"
        assert (
            summarize_tool_args(
                "mcp_custom",
                {"flag": True, "enabled": False, "items": [1, 2], "meta": {"a": 1}, "empty": None, "blank": "   "},
            )
            == ""
        )
        assert summarize_tool_args("mcp_custom", {"flag": True, "items": ["x"], "target": "ok"}) == "target=ok"
        assert (
            summarize_tool_args("custom", {"command": True, "path": "   ", "query": "fallback query"})
            == "fallback query"
        )

    def test_summarize_tool_args_truncates_and_collapses_newlines(self) -> None:
        long_cmd = "echo " + "x" * QUICK_PREVIEW_LIMIT
        shortened = summarize_tool_args("execute", {"command": long_cmd})
        assert len(shortened) == QUICK_PREVIEW_LIMIT
        assert shortened.endswith("...")

        long_glob = summarize_tool_args("glob", {"pattern": "*" * QUICK_PREVIEW_LIMIT, "path": "subdir"})
        assert len(long_glob) == QUICK_PREVIEW_LIMIT
        assert long_glob.endswith("...")

        long_mcp = summarize_tool_args("mcp_custom", {"payload": "y" * QUICK_PREVIEW_LIMIT})
        assert len(long_mcp) == QUICK_PREVIEW_LIMIT
        assert long_mcp.startswith("payload=")
        assert long_mcp.endswith("...")

        assert summarize_tool_args("execute", {"command": "line1\nline2"}) == "line1 line2"

    def test_validate_identifier_valid_names(self) -> None:
        assert validate_identifier("valid_name-123", "identifier") == "valid_name-123"
        assert validate_identifier("  spaced_name  ", "identifier") == "spaced_name"

    def test_validate_identifier_invalid_names_raise_value_error(self) -> None:
        invalid_cases = [
            "",
            "   ",
            "name with spaces",
            "name/slash",
            "name.dot",
            "name@special",
            "con",
            "CON",
            "nul",
            "aux",
            "prn",
            "com0",
            "com1",
            "lpt0",
            "lpt9",
        ]
        for invalid_name in invalid_cases:
            with self.subTest(name=invalid_name), pytest.raises(ValueError):
                validate_identifier(invalid_name, "identifier")

    def test_atomic_write_text_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "test.txt"
            atomic_write_text(target, "hello atomic world")
            assert target.is_file()
            assert target.read_text(encoding="utf-8") == "hello atomic world"

    def test_atomic_write_text_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "deep" / "nested" / "dir" / "test.txt"
            atomic_write_text(target, "nested content")
            assert target.is_file()
            assert target.read_text(encoding="utf-8") == "nested content"

    def test_atomic_write_text_cleans_up_temp_file_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "target.txt"
            with patch("os.replace", side_effect=OSError("Disk write error")), pytest.raises(OSError):
                atomic_write_text(target, "doomed content")
            # Target should not exist
            assert not target.exists()
            # Parent directory should not have any leftover .tmp files
            tmp_files = list(Path(td).glob("*.tmp"))
            assert tmp_files == []

    def test_atomic_write_text_cleans_up_temp_file_on_encoding_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "encoding_error.txt"
            with pytest.raises(UnicodeEncodeError):
                atomic_write_text(target, "\ud800")
            assert not target.exists()
            tmp_files = list(Path(td).glob("*.tmp"))
            assert tmp_files == []

    def test_extract_text_filters_empty_and_none(self) -> None:
        assert extract_text(["hello", "", None, "world"]) == "hello world"
        assert extract_text([{"text": "foo"}, {"text": ""}, {"text": "bar"}]) == "foo bar"

    def test_is_pinned_skill_message(self) -> None:
        assert is_pinned_skill_message(SimpleNamespace(additional_kwargs={"lc_source": "pinned_skill"})) is True
        assert is_pinned_skill_message(SimpleNamespace(additional_kwargs={"lc_source": "other"})) is False
        assert is_pinned_skill_message(SimpleNamespace(additional_kwargs={})) is False
        assert is_pinned_skill_message(SimpleNamespace(additional_kwargs=None)) is False
        assert is_pinned_skill_message(SimpleNamespace(additional_kwargs="pinned_skill")) is False
        assert is_pinned_skill_message(object()) is False

    def test_command_registry_constants_and_localization(self) -> None:
        assert (CMD_EFFORT, "list") in IMMEDIATE_COMMANDS
        assert (CMD_CONTEXT, "list") in IMMEDIATE_COMMANDS
        assert (CMD_SESSION, "delete") not in IMMEDIATE_COMMANDS
        assert is_immediate_command("/effort list") is True
        assert is_immediate_command("/context list") is True
        assert is_immediate_command("/session delete abc123") is False
        assert is_immediate_command("") is False
        assert CMD_MODEL not in NO_ARG_COMMANDS

        subs = get_subcommands()
        assert "set" in dict(subs[CMD_EFFORT])
        assert "list" in dict(subs[CMD_EFFORT])
        assert "status" in dict(subs[CMD_MCP])
        assert "list" in dict(subs[CMD_QUEUE])

        try:
            set_locale("en")
            en_roots = dict(get_root_commands())
            set_locale("es")
            es_roots = dict(get_root_commands())
            assert en_roots[CMD_MODEL] == "Manage models"
            assert es_roots[CMD_MODEL] == "Gestionar modelos"
        finally:
            set_locale("en")


if __name__ == "__main__":
    unittest.main()
