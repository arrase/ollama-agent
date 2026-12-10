from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from rich.console import Console

from ollama_agent.agent.episodic_memory import HistoryError
from ollama_agent.interfaces.commands.sessions import (
    delete_session,
    export_session,
    get_available_sessions,
    is_current,
    list_sessions,
    new_session,
    resume_session,
    search_sessions,
)

_serializer = JsonPlusSerializer()


class TestSessionCommands(unittest.IsolatedAsyncioTestCase):
    """Unit tests for session management and persistence."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "history.db"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _init_sample_db(self) -> None:
        """Create a history DB matching the langgraph AsyncSqliteSaver schema."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB
            );
            """
        )
        cursor.execute(
            """
            CREATE TABLE writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT,
                task_id TEXT,
                idx INTEGER,
                channel TEXT,
                type TEXT,
                value BLOB
            );
            """
        )
        for tid, ts in [
            ("session-12345678", "2026-01-01T10:00:00+00:00"),
            ("session-12345678", "2026-01-01T10:05:00+00:00"),
            ("session-87654321", "2026-01-02T09:00:00+00:00"),
        ]:
            typ, blob = _serializer.dumps_typed({"v": 1, "ts": ts})
            cursor.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
                "VALUES (?, '', ?, ?, ?)",
                (tid, f"cp-{tid}-{ts}", typ, blob),
            )
        conn.commit()
        conn.close()

    def _insert_messages(self, thread_id: str, messages: list[object], *, checkpoint_ns: str = "") -> None:
        typ, val = _serializer.dumps_typed(messages)
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, 'cp-1', 'task-1', 0, 'messages', ?, ?)",
            (thread_id, checkpoint_ns, typ, val),
        )
        conn.commit()
        conn.close()

    def test_new_session(self) -> None:
        runtime = MagicMock(thread_id="old", last_context_tokens=100)
        sid = new_session(runtime)
        assert len(sid) == 8
        assert runtime.thread_id == sid
        assert runtime.last_context_tokens == 0
        runtime.reset_session_approvals.assert_called_once()

    def test_get_available_sessions_empty_when_no_db(self) -> None:
        assert get_available_sessions(self.db_path) == []

    def test_get_available_sessions_corrupted_db_raises_history_error(self) -> None:
        self.db_path.write_text("this is not a valid sqlite database", encoding="utf-8")
        with pytest.raises(HistoryError):
            get_available_sessions(self.db_path)

    def test_get_available_sessions_ignores_subagent_checkpoints_and_lists_sessions(self) -> None:
        self._init_sample_db()
        # Add a subagent checkpoint under a non-empty namespace; root step counts must ignore it.
        conn = sqlite3.connect(str(self.db_path))
        typ, blob = _serializer.dumps_typed({"v": 1, "ts": "2026-01-01T10:06:00+00:00"})
        conn.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
            "VALUES (?, 'subagent:1', 'cp-sub', ?, ?)",
            ("session-12345678", typ, blob),
        )
        conn.commit()
        conn.close()

        sessions = get_available_sessions(self.db_path)
        assert len(sessions) == 2
        step_map = {s["thread_id"]: s["steps"] for s in sessions}
        assert step_map["session-12345678"] == 2
        assert step_map["session-87654321"] == 1

        console = Console(file=io.StringIO(), record=True)
        list_sessions(console, self.db_path, current_thread_id="session-12345678")
        out = console.export_text()
        assert "session-12345678" in out
        assert "session-87654321" in out
        assert "current" in out

    def test_get_available_sessions_missing_timestamp(self) -> None:
        self._init_sample_db()
        conn = sqlite3.connect(str(self.db_path))
        typ, blob = _serializer.dumps_typed({"v": 1})
        conn.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
            "VALUES (?, '', ?, ?, ?)",
            ("session-nots", "cp-session-nots", typ, blob),
        )
        conn.commit()
        conn.close()

        with pytest.raises(HistoryError):
            get_available_sessions(self.db_path)

    def test_resume_session(self) -> None:
        self._init_sample_db()
        console = Console(file=io.StringIO(), record=True)

        resumed_prefix = resume_session(console, "session-1", db_path=self.db_path)
        assert resumed_prefix == "session-12345678"
        resumed_exact = resume_session(console, "session-87654321", db_path=self.db_path)
        assert resumed_exact == "session-87654321"

        resumed_ambiguous = resume_session(console, "session-", db_path=self.db_path)
        assert resumed_ambiguous is None
        assert "Ambiguous session ID" in console.export_text()

        resumed_missing = resume_session(console, "missing-id", db_path=self.db_path)
        assert resumed_missing is None
        resumed_empty = resume_session(console, "", db_path=self.db_path)
        assert resumed_empty is None

    def test_delete_session_returns_resolved_thread_id_or_none(self) -> None:
        self._init_sample_db()
        console = Console(file=io.StringIO(), record=True)

        deleted = delete_session(console, "session-1234", db_path=self.db_path)
        assert deleted == "session-12345678"

        sessions_after = get_available_sessions(self.db_path)
        assert len(sessions_after) == 1
        assert sessions_after[0]["thread_id"] == "session-87654321"

        deleted_missing = delete_session(console, "missing-id", db_path=self.db_path)
        assert deleted_missing is None

    async def test_export_session_offline_from_sqlite(self) -> None:
        self._init_sample_db()
        self._insert_messages(
            "session-12345678",
            [
                HumanMessage(content="How do I create a class?"),
                AIMessage(content="Use `class MyClass:` syntax."),
            ],
        )
        console = Console(file=io.StringIO(), record=True)
        runtime_mock = MagicMock(stealth_mode=False, thread_id="session-12345678")
        runtime_mock.get_thread_messages = AsyncMock()

        out_file = Path(self.tmpdir.name) / "export_test.md"
        exported_path = await export_session(
            console, runtime_mock, "session-1234", output_path=str(out_file), db_path=self.db_path
        )

        assert exported_path == out_file.resolve()
        runtime_mock.get_thread_messages.assert_not_awaited()
        content = out_file.read_text(encoding="utf-8")
        assert "User" in content
        assert "How do I create a class?" in content
        assert "Assistant" in content
        assert "Use `class MyClass:` syntax." in content

        # Also works completely offline with runtime=None.
        out_offline = Path(self.tmpdir.name) / "export_offline.md"
        exported_offline = await export_session(
            console, None, "session-1234", output_path=str(out_offline), db_path=self.db_path
        )
        assert exported_offline == out_offline.resolve()
        assert out_offline.read_text(encoding="utf-8") == content

    async def test_export_session_stealth_uses_runtime_memory(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        runtime_mock = MagicMock(stealth_mode=True, thread_id="stealth99")
        runtime_mock.get_thread_messages = AsyncMock(
            return_value=[
                HumanMessage(content="Secret prompt"),
                AIMessage(content="Secret reply"),
            ]
        )

        out_file = Path(self.tmpdir.name) / "stealth_export.md"
        exported = await export_session(
            console, runtime_mock, "stealth99", output_path=str(out_file), db_path=self.db_path
        )

        assert exported == out_file.resolve()
        runtime_mock.get_thread_messages.assert_awaited_once_with("stealth99")
        content = out_file.read_text(encoding="utf-8")
        assert "Secret prompt" in content
        assert "Secret reply" in content

    async def test_export_session_skips_pinned_skill_messages(self) -> None:
        self._init_sample_db()
        self._insert_messages(
            "session-12345678",
            [
                HumanMessage(content="Create a git skill"),
                HumanMessage(
                    content=(
                        '<skill name="skill-creator" path="/system_skills/skill-creator/SKILL.md">\n'
                        "Secret instructions\n</skill>"
                    ),
                    additional_kwargs={"lc_source": "pinned_skill"},
                ),
                AIMessage(content="Sure, let's build your skill."),
            ],
        )
        console = Console(file=io.StringIO(), record=True)
        out_file = Path(self.tmpdir.name) / "export_pinned.md"

        exported_path = await export_session(
            console, None, "session-1234", output_path=str(out_file), db_path=self.db_path
        )

        assert exported_path is not None
        content = out_file.read_text(encoding="utf-8")
        assert "Create a git skill" in content
        assert "Sure, let's build your skill." in content
        assert "<skill" not in content
        assert "Secret instructions" not in content

    async def test_export_session_not_found(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        runtime_mock = MagicMock(stealth_mode=False, thread_id="other")
        runtime_mock.get_thread_messages = AsyncMock(return_value=[])

        res = await export_session(console, runtime_mock, "nonexistent-id", db_path=self.db_path)

        assert res is None
        runtime_mock.get_thread_messages.assert_not_called()
        assert "not found" in console.export_text()

    def test_search_sessions_and_rich_markup_escaping(self) -> None:
        console = Console(file=io.StringIO(), record=True)

        # Empty query
        search_sessions(console, "", db_path=self.db_path)
        assert "Please provide a search query" in console.export_text()

        # No database
        console_nodb = Console(file=io.StringIO(), record=True)
        search_sessions(console_nodb, "python", db_path=self.db_path)
        assert "No sessions found" in console_nodb.export_text()

        # Populated search using real checkpoint_ns schema and Rich markup tokens inside content.
        self._init_sample_db()
        self._insert_messages(
            "session-12345678",
            [
                HumanMessage(content="Explain python async with [red]danger[/red] and [/bold] tags"),
                AIMessage(content="Async uses asyncio event loop safely."),
            ],
        )

        console_search = Console(file=io.StringIO(), record=True, width=200)
        search_sessions(console_search, "async", db_path=self.db_path)
        out = console_search.export_text()
        assert "session-" in out
        assert "Explain python async" in out
        assert "[red]danger[/red]" in out
        assert "[/bold]" in out

    def test_is_current_exact_match_only(self) -> None:
        assert is_current("12345678", "12345678")
        assert not is_current("12345678", "1234")
        assert not is_current("1234", "12345678")
        assert not is_current("", "1234")
        assert not is_current("1234", "")
        assert not is_current("", "")
        assert not is_current("abcd", "1234")

    async def test_export_session_with_tool_calls_dynamic_fences_and_nested_dir(self) -> None:
        self._init_sample_db()
        self._insert_messages(
            "session-12345678",
            [
                AIMessage(
                    content="I am calling a tool.",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "write_file",
                            "args": {"content": "```python\nprint('hi')\n```"},
                        }
                    ],
                ),
                ToolMessage(
                    tool_call_id="call_1",
                    name="write_file",
                    content="````md\n```py\npass\n```\n````",
                ),
            ],
        )
        console = Console(file=io.StringIO(), record=True)

        out_file = Path(self.tmpdir.name) / "nested" / "dir" / "export_test.md"
        exported_path = await export_session(
            console, None, "session-1234", output_path=str(out_file), db_path=self.db_path
        )

        assert exported_path == out_file.resolve()
        content = out_file.read_text(encoding="utf-8")
        assert "Tool: write_file" in content
        # Args contain a 3-backtick run -> fenced with 4 backticks.
        assert "````json\n" in content
        assert "\n````\n" in content
        # Tool output contains a 4-backtick run -> fenced with 5 backticks.
        assert "`````\n````md\n```py\npass\n```\n````\n`````" in content

    async def test_delete_and_export_session_ambiguous_prefix(self) -> None:
        self._init_sample_db()
        console_del = Console(file=io.StringIO(), record=True)
        deleted_ambiguous = delete_session(console_del, "session-", db_path=self.db_path)
        assert deleted_ambiguous is None
        assert "Ambiguous session ID" in console_del.export_text()

        console_exp = Console(file=io.StringIO(), record=True)
        res = await export_session(console_exp, None, "session-", db_path=self.db_path)
        assert res is None
        assert "Ambiguous session ID" in console_exp.export_text()

    async def test_uncreatable_parent_is_reported_not_raised(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        session_id = "abc12345"
        # A path under an existing *file* cannot have its parent created.
        blocker = Path(self.tmpdir.name) / "blocker"
        blocker.write_text("x", encoding="utf-8")
        target = str(blocker / "sub" / "out.md")
        with (
            patch(
                "ollama_agent.interfaces.commands.sessions.get_available_sessions",
                return_value=[{"thread_id": session_id, "steps": 1, "timestamp": ""}],
            ),
            patch(
                "ollama_agent.interfaces.commands.sessions.load_thread_messages",
                return_value=[HumanMessage(content="hi")],
            ),
        ):
            result = await export_session(console, None, session_id, output_path=target)
        assert result is None
        assert "Failed to export" in console.export_text()

    async def test_export_session_path_resolution_errors_reported_not_raised(self) -> None:
        session_id = "abc12345"
        fake_sessions = [{"thread_id": session_id, "steps": 1, "timestamp": ""}]
        fake_messages = [HumanMessage(content="hi")]

        console_home = Console(file=io.StringIO(), record=True)
        with (
            patch("ollama_agent.interfaces.commands.sessions.get_available_sessions", return_value=fake_sessions),
            patch("ollama_agent.interfaces.commands.sessions.load_thread_messages", return_value=fake_messages),
            patch.object(Path, "expanduser", side_effect=RuntimeError("Could not determine home directory.")),
        ):
            result = await export_session(console_home, None, session_id, output_path="~/out.md")
        assert result is None
        out_home = console_home.export_text()
        assert "Failed to export session to ~/out.md" in out_home
        assert "Could not determine home directory." in out_home

        console_null = Console(file=io.StringIO(), record=True)
        with (
            patch("ollama_agent.interfaces.commands.sessions.get_available_sessions", return_value=fake_sessions),
            patch("ollama_agent.interfaces.commands.sessions.load_thread_messages", return_value=fake_messages),
        ):
            result_null = await export_session(console_null, None, session_id, output_path="bad\x00out.md")
        assert result_null is None
        assert "Failed to export" in console_null.export_text()

    async def test_export_session_uses_atomic_write(self) -> None:
        self._init_sample_db()
        self._insert_messages("session-12345678", [HumanMessage(content="atomic check")])
        console = Console(file=io.StringIO(), record=True)
        out_file = Path(self.tmpdir.name) / "atomic_export.md"

        with patch(
            "ollama_agent.interfaces.commands.sessions.atomic_write_text",
            wraps=lambda p, text: p.write_text(text, encoding="utf-8"),
        ) as mock_atomic:
            exported = await export_session(
                console, None, "session-1234", output_path=str(out_file), db_path=self.db_path
            )
        assert exported == out_file.resolve()
        mock_atomic.assert_called_once()
        assert mock_atomic.call_args.args[0] == out_file.resolve()
        assert "atomic check" in mock_atomic.call_args.args[1]


if __name__ == "__main__":
    unittest.main()
