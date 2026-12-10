from __future__ import annotations

import asyncio
import contextvars
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import FakeToolChatModel
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Overwrite

from ollama_agent.agent import AgentRuntime
from ollama_agent.agent import builtin_tools as builtin_tools_mod
from ollama_agent.agent.builtin_tools import (
    get_active_thread_id,
    get_tool_timeout,
    search_past_conversations,
    set_active_thread_id,
    set_tool_timeout,
)
from ollama_agent.agent.episodic_memory import (
    HistoryError,
    connect_history,
    format_iso_timestamp,
    format_past_conversations_context,
    get_past_conversation_transcript,
    load_past_conversations,
    load_past_user_prompts,
    load_thread_messages,
    read_session_timestamps,
    search_past_conversations_in_db,
)
from ollama_agent.settings import Settings


class TestEpisodicMemory(unittest.IsolatedAsyncioTestCase):
    """Unit and integration tests for episodic memory loading, search, and namespace isolation."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "history.db"
        self.serializer = JsonPlusSerializer()
        set_active_thread_id("")

    def tearDown(self) -> None:
        set_active_thread_id("")
        self.tmpdir.cleanup()

    def _seed_db(self, db_path: Path | None = None) -> None:
        target = db_path or self.db_path
        conn = sqlite3.connect(str(target))
        cur = conn.cursor()
        cur.execute(
            """CREATE TABLE checkpoints (
                thread_id TEXT,
                checkpoint_ns TEXT DEFAULT '',
                checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB
            );"""
        )
        cur.execute(
            """CREATE TABLE writes (
                thread_id TEXT,
                checkpoint_ns TEXT DEFAULT '',
                checkpoint_id TEXT,
                task_id TEXT,
                idx INTEGER,
                channel TEXT,
                type TEXT,
                value BLOB
            );"""
        )

        # Thread 1: FastAPI and Docker discussion (2026-08-20)
        t1_chk = {"ts": "2026-08-20T10:00:00+00:00"}
        chk_typ1, chk_val1 = self.serializer.dumps_typed(t1_chk)
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-100", "cp-1", chk_typ1, chk_val1),
        )
        t1_msgs = [
            HumanMessage(content="How do I dockerize a FastAPI application?"),
            AIMessage(content="You should create a Dockerfile using python:3.11-slim and install uvicorn."),
        ]
        typ1, val1 = self.serializer.dumps_typed(t1_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-100", "cp-1", "task-1", 0, "messages", typ1, val1),
        )

        # Thread 2: React frontend setup (2026-08-21)
        t2_chk = {"ts": "2026-08-21T14:30:00+00:00"}
        chk_typ2, chk_val2 = self.serializer.dumps_typed(t2_chk)
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-200", "cp-2", chk_typ2, chk_val2),
        )
        t2_msgs = [
            HumanMessage(content="Set up a React Vite project with TypeScript."),
            AIMessage(content="Run npm create vite@latest my-app -- --template react-ts."),
        ]
        typ2, val2 = self.serializer.dumps_typed(t2_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-200", "cp-2", "task-2", 0, "messages", typ2, val2),
        )

        # Thread 3: PostgreSQL and Alembic migrations (2026-08-22)
        t3_chk = {"ts": "2026-08-22T08:15:00+00:00"}
        chk_typ3, chk_val3 = self.serializer.dumps_typed(t3_chk)
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-300", "cp-3", chk_typ3, chk_val3),
        )
        t3_msgs = [
            HumanMessage(content="How to handle PostgreSQL migrations with Alembic?"),
            AIMessage(content="Run alembic revision --autogenerate and alembic upgrade head."),
            ToolMessage(content="Migration output: success", tool_call_id="call-1"),
        ]
        typ3, val3 = self.serializer.dumps_typed(t3_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-300", "cp-3", "task-3", 0, "messages", typ3, val3),
        )

        conn.commit()
        conn.close()

    def test_load_past_conversations_empty_db(self) -> None:
        assert load_past_conversations(self.db_path) == {}
        assert load_thread_messages("thread-100", self.db_path) == []

    def test_load_past_user_prompts_empty_db(self) -> None:
        assert load_past_user_prompts(self.db_path) == []

    def test_load_past_user_prompts_with_data(self) -> None:
        self._seed_db()
        prompts = load_past_user_prompts(self.db_path)
        assert prompts == [
            "How do I dockerize a FastAPI application?",
            "Set up a React Vite project with TypeScript.",
            "How to handle PostgreSQL migrations with Alembic?",
        ]

    def test_load_past_conversations_with_data(self) -> None:
        self._seed_db()
        convs = load_past_conversations(self.db_path)
        assert len(convs) == 3
        assert "thread-100" in convs
        assert "thread-200" in convs
        assert "thread-300" in convs
        assert len(convs["thread-100"]["messages"]) == 2
        assert len(convs["thread-300"]["messages"]) == 3
        assert "2026-08-20" in convs["thread-100"]["formatted_date"]

    def test_load_past_conversations_exclude_thread_exact_match(self) -> None:
        self._seed_db()
        convs_exact = load_past_conversations(self.db_path, exclude_thread_id="thread-200")
        assert len(convs_exact) == 2
        assert "thread-200" not in convs_exact

        # A prefix must NOT accidentally exclude longer thread IDs
        convs_prefix = load_past_conversations(self.db_path, exclude_thread_id="thread-2")
        assert len(convs_prefix) == 3
        assert "thread-200" in convs_prefix

    def test_connect_history_handles_hash_in_directory_path(self) -> None:
        special_dir = Path(self.tmpdir.name) / "dir#1"
        special_dir.mkdir()
        special_db = special_dir / "history.db"
        self._seed_db(special_db)

        convs = load_past_conversations(special_db)
        assert set(convs) == {"thread-100", "thread-200", "thread-300"}
        with connect_history(special_db) as conn:
            timestamps = read_session_timestamps(conn.cursor())
            assert [tid for tid, _ in timestamps] == ["thread-100", "thread-200", "thread-300"]

    def test_search_past_conversations_in_db(self) -> None:
        self._seed_db()

        results = search_past_conversations_in_db("fastapi docker", db_path=self.db_path)
        assert len(results) >= 1
        assert results[0]["thread_id"] == "thread-100"
        assert "FastAPI" in results[0]["snippets"][0]
        assert "2026-08-20" in results[0]["formatted_date"]

        results_alembic = search_past_conversations_in_db("alembic", db_path=self.db_path)
        assert len(results_alembic) == 1
        assert results_alembic[0]["thread_id"] == "thread-300"

        # Exact date and HH:MM time match
        results_date = search_past_conversations_in_db("2026-08-21", db_path=self.db_path)
        assert len(results_date) == 1
        assert results_date[0]["thread_id"] == "thread-200"

        results_time = search_past_conversations_in_db("14:30", db_path=self.db_path)
        assert len(results_time) == 1
        assert results_time[0]["thread_id"] == "thread-200"

        # Bare digits like "20" or "08" must NOT match every session's date string
        assert search_past_conversations_in_db("20", db_path=self.db_path) == []
        assert search_past_conversations_in_db("08", db_path=self.db_path) == []
        # "1" only matches thread-100 ("python:3.11-slim"), NOT thread-200 ("2026-08-21 14:30 UTC")
        assert [r["thread_id"] for r in search_past_conversations_in_db("1", db_path=self.db_path)] == ["thread-100"]

        assert search_past_conversations_in_db("quantum computing", db_path=self.db_path) == []
        assert search_past_conversations_in_db("", db_path=self.db_path) == []

    def test_scoring_prefers_distinct_coverage_and_word_boundaries_over_repetition(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()

        # Thread spam: repeats "auth" 30 times, never mentions "oauth"
        c_typ, c_val = self.serializer.dumps_typed({"ts": "2026-08-26T10:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-spam", "cp-spam", c_typ, c_val),
        )
        t_spam, v_spam = self.serializer.dumps_typed(
            [HumanMessage(content=" ".join(["auth"] * 30)), AIMessage(content="auth auth auth")]
        )
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-spam", "cp-spam", "t-spam", 0, "messages", t_spam, v_spam),
        )

        # Thread coverage: mentions both "auth" and "oauth" once each
        c_typ2, c_val2 = self.serializer.dumps_typed({"ts": "2026-08-25T10:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-both", "cp-both", c_typ2, c_val2),
        )
        t_both, v_both = self.serializer.dumps_typed([HumanMessage(content="Configure auth with oauth")])
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-both", "cp-both", "t-both", 0, "messages", t_both, v_both),
        )

        # Thread substring: only contains "author" (not whole word "auth")
        c_typ3, c_val3 = self.serializer.dumps_typed({"ts": "2026-08-27T10:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-sub", "cp-sub", c_typ3, c_val3),
        )
        t_sub, v_sub = self.serializer.dumps_typed([HumanMessage(content="Who is the author of this book?")])
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-sub", "cp-sub", "t-sub", 0, "messages", t_sub, v_sub),
        )
        conn.commit()
        conn.close()

        multi = search_past_conversations_in_db("auth oauth", db_path=self.db_path, limit=3)
        assert multi[0]["thread_id"] == "thread-both"

        single = search_past_conversations_in_db("auth", db_path=self.db_path, limit=5)
        ranked_ids = [r["thread_id"] for r in single]
        assert ranked_ids.index("thread-both") < ranked_ids.index("thread-sub")

    def test_load_past_conversations_thread_without_checkpoint(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        t_msgs = [HumanMessage(content="Orphan message")]
        typ, val = self.serializer.dumps_typed(t_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("orphan-thread", "cp-orphan", "task-orphan", 0, "messages", typ, val),
        )
        conn.commit()
        conn.close()

        conversations = load_past_conversations(self.db_path)
        assert "orphan-thread" not in conversations
        assert "thread-100" in conversations

    def test_search_past_conversations_limit(self) -> None:
        self._seed_db()
        results = search_past_conversations_in_db("how to", db_path=self.db_path, limit=1)
        assert len(results) == 1

    def test_format_past_conversations_context(self) -> None:
        empty_formatted = format_past_conversations_context([])
        assert "No relevant past conversations found" in empty_formatted

        sample_results = [
            {
                "thread_id": "thread-12345678",
                "score": 3,
                "formatted_date": "2026-08-21 14:30 UTC",
                "snippets": ["[User]: How to configure CORS?", "[Assistant]: Use CORSMiddleware."],
                "total_messages": 2,
            }
        ]
        formatted = format_past_conversations_context(sample_results)
        assert "Session #1 (thread-1)" in formatted
        assert "2026-08-21 14:30 UTC" in formatted
        assert "[User]: How to configure CORS?" in formatted
        assert "[Assistant]: Use CORSMiddleware." in formatted

    async def test_search_past_conversations_tool(self) -> None:
        self._seed_db()
        set_active_thread_id("thread-100")

        with patch("ollama_agent.agent.builtin_tools.HISTORY_DB_PATH", self.db_path):
            output = await search_past_conversations.ainvoke({"query": "React Vite"})
            assert "react" in output.lower()
            assert "thread-2" in output
            assert "2026-08-21" in output

            output_active = await search_past_conversations.ainvoke({"query": "FastAPI"})
            assert "No relevant past conversations found" in output_active

            # Non-positive limit returns error string instead of raising bare ValueError
            err_zero = await search_past_conversations.ainvoke({"query": "x", "limit": 0})
            assert "Limit must be greater than 0" in err_zero
            err_neg = await search_past_conversations.ainvoke({"query": "React Vite", "limit": -5})
            assert "Limit must be greater than 0" in err_neg

    def test_tool_timeout_setter_getter(self) -> None:
        set_tool_timeout(45)
        assert get_tool_timeout() == 45

        with pytest.raises(ValueError):
            set_tool_timeout(0)

        with pytest.raises(ValueError):
            set_tool_timeout(-5)

    def test_format_iso_timestamp(self) -> None:
        # Naive timestamp must NOT be labeled UTC
        assert format_iso_timestamp("2026-08-20T10:00:00") == "2026-08-20 10:00"
        # Timezone-aware timestamp is converted to UTC and labeled UTC
        assert format_iso_timestamp("2026-08-20T12:00:00+02:00") == "2026-08-20 10:00 UTC"

    def test_load_with_scalar_message(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute(
            """CREATE TABLE checkpoints (
                thread_id TEXT,
                checkpoint_ns TEXT DEFAULT '',
                checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB
            );"""
        )
        cur.execute(
            """CREATE TABLE writes (
                thread_id TEXT,
                checkpoint_ns TEXT DEFAULT '',
                checkpoint_id TEXT,
                task_id TEXT,
                idx INTEGER,
                channel TEXT,
                type TEXT,
                value BLOB
            );"""
        )
        t_chk = {"ts": "2026-08-20T10:00:00"}
        chk_typ, chk_val = self.serializer.dumps_typed(t_chk)
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-scalar", "cp-scalar", chk_typ, chk_val),
        )
        scalar_msg = HumanMessage(content="Scalar prompt question")
        typ, val = self.serializer.dumps_typed(scalar_msg)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-scalar", "cp-scalar", "task-scalar", 0, "messages", typ, val),
        )
        conn.commit()
        conn.close()

        prompts = load_past_user_prompts(self.db_path)
        assert prompts == ["Scalar prompt question"]

        convs = load_past_conversations(self.db_path)
        assert "thread-scalar" in convs
        assert len(convs["thread-scalar"]["messages"]) == 1
        assert convs["thread-scalar"]["messages"][0].content == "Scalar prompt question"

    def test_corrupted_checkpoint_raises_history_error(self) -> None:
        for bad_payload in ({"no_ts_key": 123}, {"ts": "not-an-iso-timestamp"}):
            with self.subTest(payload=bad_payload):
                self._seed_db()
                conn = sqlite3.connect(str(self.db_path))
                cur = conn.cursor()
                chk_typ, chk_val = self.serializer.dumps_typed(bad_payload)
                cur.execute(
                    "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
                    ("thread-bad", "cp-bad", chk_typ, chk_val),
                )
                conn.commit()
                conn.close()

                with pytest.raises(HistoryError):
                    load_past_conversations(self.db_path)
                self.db_path.unlink()

    def test_overwrite_and_in_place_message_id_update(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        chk_typ, chk_val = self.serializer.dumps_typed({"ts": "2026-08-23T12:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-ow", "cp-ow", chk_typ, chk_val),
        )
        msg1 = HumanMessage(content="Before overwrite", id="msg-1")
        msg2 = HumanMessage(content="After overwrite", id="msg-2")
        msg3 = AIMessage(content="Initial reply", id="msg-3")
        msg2_edited = HumanMessage(content="After HITL edit", id="msg-2")
        t1, v1 = self.serializer.dumps_typed([msg1])
        t2, v2 = self.serializer.dumps_typed(Overwrite(value=[msg2, msg3]))
        t3, v3 = self.serializer.dumps_typed([msg2_edited])
        cur.executemany(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("thread-ow", "cp-ow", "t1", 0, "messages", t1, v1),
                ("thread-ow", "cp-ow", "t2", 1, "messages", t2, v2),
                ("thread-ow", "cp-ow", "t3", 2, "messages", t3, v3),
            ],
        )
        conn.commit()
        conn.close()

        convs = load_past_conversations(self.db_path)
        assert [m.content for m in convs["thread-ow"]["messages"]] == ["After HITL edit", "Initial reply"]

        direct_msgs = load_thread_messages("thread-ow", self.db_path)
        assert [m.content for m in direct_msgs] == ["After HITL edit", "Initial reply"]

    def test_subagent_checkpoint_ns_isolated_from_root_history(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()

        # Subagent checkpoint & Overwrite write inside non-empty checkpoint_ns MUST NOT erase parent thread-100
        sub_chk_typ, sub_chk_val = self.serializer.dumps_typed({"ts": "2026-08-29T12:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
            "VALUES (?, ?, ?, ?, ?)",
            ("thread-100", "tools:sub-1", "cp-sub-1", sub_chk_typ, sub_chk_val),
        )
        sub_ow_typ, sub_ow_val = self.serializer.dumps_typed(
            Overwrite(value=[HumanMessage(content="Internal subagent instruction")])
        )
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("thread-100", "tools:sub-1", "cp-sub-1", "t-sub", 0, "messages", sub_ow_typ, sub_ow_val),
        )
        conn.commit()
        conn.close()

        prompts = load_past_user_prompts(self.db_path)
        assert "Internal subagent instruction" not in prompts
        assert "How do I dockerize a FastAPI application?" in prompts

        convs = load_past_conversations(self.db_path)
        assert convs["thread-100"]["formatted_date"] == "2026-08-20 10:00 UTC"
        assert [m.content for m in convs["thread-100"]["messages"]] == [
            "How do I dockerize a FastAPI application?",
            "You should create a Dockerfile using python:3.11-slim and install uvicorn.",
        ]

        direct = load_thread_messages("thread-100", self.db_path)
        assert [m.content for m in direct] == [
            "How do I dockerize a FastAPI application?",
            "You should create a Dockerfile using python:3.11-slim and install uvicorn.",
        ]

    async def test_real_deepagents_subagent_writes_do_not_pollute_episodic_memory(self) -> None:
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            sub_model = FakeToolChatModel(
                messages=iter([AIMessage(content="Subagent private analysis")]),
                disable_streaming=True,
            )
            main_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {
                                        "description": "SUBAGENT_INTERNAL_PROMPT_MARKER",
                                        "subagent_type": "helper",
                                    },
                                    "id": "call-task-real",
                                }
                            ],
                        ),
                        AIMessage(content="Final answer to user."),
                    ]
                ),
                disable_streaming=True,
            )
            async with AsyncSqliteSaver.from_conn_string(str(self.db_path)) as saver:
                await saver.setup()
                graph = create_deep_agent(
                    model=main_model,
                    backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                    checkpointer=saver,
                    subagents=[
                        {
                            "name": "helper",
                            "description": "Helper subagent",
                            "system_prompt": "Help.",
                            "model": sub_model,
                        }
                    ],
                )
                runtime = AgentRuntime(settings=Settings(), thread_id="real-sub-thread")
                runtime.graph = graph
                _ = [e async for e in runtime.run_streamed("User top-level request")]

        prompts = load_past_user_prompts(self.db_path)
        assert prompts == ["User top-level request"]
        assert "SUBAGENT_INTERNAL_PROMPT_MARKER" not in prompts

        msgs = load_thread_messages("real-sub-thread", self.db_path)
        assert any(isinstance(m, HumanMessage) and m.content == "User top-level request" for m in msgs)
        assert any(isinstance(m, AIMessage) and m.content == "Final answer to user." for m in msgs)
        assert not any(isinstance(m, HumanMessage) and m.content == "SUBAGENT_INTERNAL_PROMPT_MARKER" for m in msgs)

    def test_search_matches_tool_calls_and_tool_messages(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        chk_typ, chk_val = self.serializer.dumps_typed({"ts": "2026-08-24T09:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-400", "cp-4", chk_typ, chk_val),
        )
        t4_msgs = [
            HumanMessage(content="Run the test suite"),
            AIMessage(
                content="",
                tool_calls=[{"name": "execute", "args": {"command": "pytest -k auth"}, "id": "tc-1"}],
            ),
            ToolMessage(content="1 passed in 0.12s", tool_call_id="tc-1"),
        ]
        typ4, val4 = self.serializer.dumps_typed(t4_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-400", "cp-4", "task-4", 0, "messages", typ4, val4),
        )
        conn.commit()
        conn.close()

        tc_results = search_past_conversations_in_db("pytest auth", db_path=self.db_path)
        assert len(tc_results) == 1
        assert tc_results[0]["thread_id"] == "thread-400"
        assert any("[Tool]: execute(" in s and "pytest -k auth" in s for s in tc_results[0]["snippets"])

        tm_results = search_past_conversations_in_db("Migration output: success", db_path=self.db_path)
        assert len(tm_results) >= 1
        assert tm_results[0]["thread_id"] == "thread-300"
        assert any("[Tool]: Migration output: success" in s for s in tm_results[0]["snippets"])

    async def test_get_past_conversation_transcript_and_tool_session_id(self) -> None:
        self._seed_db()

        assert "not found" in get_past_conversation_transcript("   ", db_path=self.db_path)

        missing = get_past_conversation_transcript("thread-999", db_path=self.db_path)
        assert "Session 'thread-999' not found." in missing

        ambiguous = get_past_conversation_transcript("thread-", db_path=self.db_path)
        assert "Ambiguous session ID 'thread-'." in ambiguous
        assert "thread-100" in ambiguous

        prefix_transcript = get_past_conversation_transcript("thread-3", db_path=self.db_path)
        assert "### Session (thread-3)" in prefix_transcript
        assert "[User]: How to handle PostgreSQL migrations with Alembic?" in prefix_transcript
        assert "[Assistant]: Run alembic revision --autogenerate and alembic upgrade head." in prefix_transcript
        assert "[Tool]: Migration output: success" in prefix_transcript

        exact_transcript = get_past_conversation_transcript("thread-300", db_path=self.db_path)
        assert exact_transcript == prefix_transcript

        with patch("ollama_agent.agent.builtin_tools.HISTORY_DB_PATH", self.db_path):
            tool_output = await search_past_conversations.ainvoke({"session_id": "thread-300"})
            assert tool_output == exact_transcript

    def test_pinned_skill_messages_skipped_across_episodic_memory(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        chk_typ, chk_val = self.serializer.dumps_typed({"ts": "2026-08-25T11:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-pinned", "cp-pinned", chk_typ, chk_val),
        )
        pinned_msgs = [
            HumanMessage(content="Create a custom linter skill"),
            HumanMessage(
                content=(
                    '<skill name="skill-creator" path="/system_skills/skill-creator/SKILL.md">\n'
                    "UniquePinnedMarkerXYZ\n</skill>"
                ),
                additional_kwargs={"lc_source": "pinned_skill"},
            ),
            AIMessage(content="I will help you create the linter skill."),
        ]
        typ, val = self.serializer.dumps_typed(pinned_msgs)
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-pinned", "cp-pinned", "task-pinned", 0, "messages", typ, val),
        )
        conn.commit()
        conn.close()

        prompts = load_past_user_prompts(self.db_path)
        assert "Create a custom linter skill" in prompts
        assert not any("UniquePinnedMarkerXYZ" in p or "<skill" in p for p in prompts)

        assert search_past_conversations_in_db("UniquePinnedMarkerXYZ", db_path=self.db_path) == []
        linter_results = search_past_conversations_in_db("linter", db_path=self.db_path)
        assert len(linter_results) == 1
        assert linter_results[0]["thread_id"] == "thread-pinned"
        assert any("Create a custom linter skill" in s for s in linter_results[0]["snippets"])
        assert not any("UniquePinnedMarkerXYZ" in s or "<skill" in s for s in linter_results[0]["snippets"])

        transcript = get_past_conversation_transcript("thread-pinned", db_path=self.db_path)
        assert "[User]: Create a custom linter skill" in transcript
        assert "[Assistant]: I will help you create the linter skill." in transcript
        assert "UniquePinnedMarkerXYZ" not in transcript
        assert "<skill" not in transcript

    def test_remove_message_and_remove_all_messages_applied(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        chk_typ, chk_val = self.serializer.dumps_typed({"ts": "2026-08-28T12:00:00+00:00"})
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-rm", "cp-rm", chk_typ, chk_val),
        )
        m1 = HumanMessage(content="First", id="m1")
        m2 = AIMessage(content="Second", id="m2")
        m3 = HumanMessage(content="Third", id="m3")
        m3_edited = HumanMessage(content="Third edited", id="m3")
        m4 = HumanMessage(content="Fresh after clear", id="m4")

        writes = [
            ("t1", 0, self.serializer.dumps_typed([m1, m2, m3])),
            ("t2", 1, self.serializer.dumps_typed([RemoveMessage(id="m2"), RemoveMessage(id="missing")])),
            ("t3", 2, self.serializer.dumps_typed([m3_edited])),
        ]
        for task_id, idx, (typ, val) in writes:
            cur.execute(
                "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("thread-rm", "cp-rm", task_id, idx, "messages", typ, val),
            )
        conn.commit()

        msgs_partial = load_thread_messages("thread-rm", self.db_path)
        assert [m.content for m in msgs_partial] == ["First", "Third edited"]

        rm_all_typ, rm_all_val = self.serializer.dumps_typed([RemoveMessage(id=REMOVE_ALL_MESSAGES), m4])
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-rm", "cp-rm", "t4", 3, "messages", rm_all_typ, rm_all_val),
        )
        conn.commit()
        conn.close()

        msgs_after_clear = load_thread_messages("thread-rm", self.db_path)
        assert [m.content for m in msgs_after_clear] == ["Fresh after clear"]

    def test_unknown_serialization_type_raises_history_error(self) -> None:
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel, type, value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("thread-100", "cp-1", "t-bad", 99, "messages", "unknown_codec", b"{}"),
        )
        conn.commit()
        conn.close()

        with pytest.raises(HistoryError):
            load_thread_messages("thread-100", self.db_path)

        self.db_path.unlink()
        self._seed_db()
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) VALUES (?, ?, ?, ?)",
            ("thread-bad-codec", "cp-bad", "unknown_codec", b"{}"),
        )
        conn.commit()
        conn.close()

        with pytest.raises(HistoryError):
            load_past_conversations(self.db_path)

    def test_conversations_omit_duplicate_timestamp_and_sort_by_formatted_date(self) -> None:
        self._seed_db()
        convs = load_past_conversations(self.db_path)
        for data in convs.values():
            assert "timestamp" not in data
            assert "formatted_date" in data

        results = search_past_conversations_in_db("how", db_path=self.db_path, limit=5)
        assert len(results) == 2
        assert all("timestamp" not in r for r in results)
        # Same score -> newer formatted_date (2026-08-22) comes before older (2026-08-20)
        assert [r["thread_id"] for r in results] == ["thread-300", "thread-100"]

    async def test_builtin_tool_contextvars_isolated_across_contexts_and_tasks(self) -> None:
        assert "RuntimeToolState" not in builtin_tools_mod.__all__
        assert "get_tool_state" not in builtin_tools_mod.__all__

        set_tool_timeout(30)
        set_active_thread_id("parent-thread")

        def run_in_copy() -> tuple[int, str]:
            set_tool_timeout(99)
            set_active_thread_id("copied-thread")
            return get_tool_timeout(), get_active_thread_id()

        copied_timeout, copied_thread = contextvars.copy_context().run(run_in_copy)
        assert (copied_timeout, copied_thread) == (99, "copied-thread")
        assert get_tool_timeout() == 30
        assert get_active_thread_id() == "parent-thread"

        barrier = asyncio.Event()

        async def worker(timeout_val: int, thread_val: str) -> tuple[int, str]:
            set_tool_timeout(timeout_val)
            set_active_thread_id(thread_val)
            await barrier.wait()
            return get_tool_timeout(), get_active_thread_id()

        t1 = asyncio.create_task(worker(45, "task-a"))
        t2 = asyncio.create_task(worker(75, "task-b"))
        await asyncio.sleep(0)
        barrier.set()
        res1, res2 = await asyncio.gather(t1, t2)

        assert res1 == (45, "task-a")
        assert res2 == (75, "task-b")
        assert get_tool_timeout() == 30
        assert get_active_thread_id() == "parent-thread"


if __name__ == "__main__":
    unittest.main()
