from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, Interrupt

from ollama_agent.agent.builtin_tools import (
    get_active_thread_id,
    get_rag_manager,
    get_tool_timeout,
    rag_search,
    reset_tool_state,
    set_active_thread_id,
    set_rag_manager,
    set_tool_timeout,
)
from ollama_agent.agent.middleware import LiveMemoryMiddleware, _resolve_tool_timeout, _stream_tool_events
from ollama_agent.rag import RAGError


def _rag_tool_call(query: str, *, call_id: str = "call-rag-1", top_k: int | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {"query": query}
    if top_k is not None:
        args["top_k"] = top_k
    return {"name": "rag_search", "args": args, "id": call_id, "type": "tool_call"}


class TestMiddlewareAndBuiltinTools(unittest.IsolatedAsyncioTestCase):
    """Unit tests for tool streaming middleware, LiveMemoryMiddleware, and built-in tools."""

    def setUp(self) -> None:
        reset_tool_state()

    def tearDown(self) -> None:
        reset_tool_state()

    async def test_stream_tool_events_emits_events_and_result(self) -> None:
        mock_runtime = MagicMock()
        mock_runtime.stream_writer = MagicMock()

        async def dummy_handler(_req: object) -> MagicMock:
            return MagicMock(content="done")

        req = ToolCallRequest(
            tool_call={"name": "web_search", "args": {"q": "python"}, "id": "call-1"},
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
            res = await _stream_tool_events(req, dummy_handler)
            assert res.content == "done"
            assert mock_runtime.stream_writer.call_count == 2
            call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
            out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
            assert call_event == {
                "type": "tool_call",
                "name": "web_search",
                "call_id": "call-1",
                "summary": "python",
            }
            assert out_event["type"] == "tool_output"
            assert out_event["name"] == "web_search"
            assert out_event["call_id"] == "call-1"
            assert out_event["output_len"] == len("done")
            assert isinstance(out_event["duration_ms"], int)
            assert out_event["duration_ms"] >= 0
            assert out_event["is_error"] is False

    async def test_stream_tool_events_task_subagent_type(self) -> None:
        mock_runtime = MagicMock()

        async def dummy_handler(_req: object) -> str:
            return "simple string result"

        req = ToolCallRequest(
            tool_call={
                "name": "task",
                "args": {"subagent_type": "analyst"},
                "id": "call-2b",
            },
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
            res = await _stream_tool_events(req, dummy_handler)

        assert res == "simple string result"
        call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
        assert call_event == {
            "type": "tool_call",
            "name": "task",
            "call_id": "call-2b",
            "agent_name": "analyst",
        }
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert out_event["type"] == "tool_output"
        assert out_event["name"] == "task"
        assert out_event["call_id"] == "call-2b"
        assert out_event["agent_name"] == "analyst"
        assert out_event["output_len"] == len("simple string result")
        assert isinstance(out_event["duration_ms"], int)
        assert out_event["duration_ms"] >= 0
        assert out_event["is_error"] is False

    async def test_stream_tool_events_non_task_with_subagent_type_arg_is_not_misattributed(self) -> None:
        mock_runtime = MagicMock()
        mock_runtime.config = {"metadata": {}}

        async def dummy_handler(_req: object) -> str:
            return "ok"

        req = ToolCallRequest(
            tool_call={
                "name": "custom_mcp_tool",
                "args": {"subagent_type": "not-a-subagent"},
                "id": "call-mcp-1",
            },
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
            await _stream_tool_events(req, dummy_handler)

        call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert "agent_name" not in call_event
        assert "agent_name" not in out_event

    async def test_stream_tool_events_inside_subagent_uses_lc_agent_name(self) -> None:
        mock_runtime = MagicMock()
        mock_runtime.config = {
            "metadata": {
                "lc_agent_name": "code-reviewer",
                "lc_subagent_tool_call_id": "call-task-1",
            }
        }

        async def dummy_handler(_req: object) -> str:
            return "file content"

        req = ToolCallRequest(
            tool_call={
                "name": "read_file",
                "args": {"file_path": "main.py"},
                "id": "sub-call-1",
            },
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
            res = await _stream_tool_events(req, dummy_handler)

        assert res == "file content"
        call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
        assert call_event == {
            "type": "tool_call",
            "name": "read_file",
            "call_id": "sub-call-1",
            "summary": "main.py",
            "agent_name": "code-reviewer",
        }
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert isinstance(out_event["duration_ms"], int)
        assert out_event["duration_ms"] >= 0
        assert out_event == {
            "type": "tool_output",
            "name": "read_file",
            "call_id": "sub-call-1",
            "output_len": len("file content"),
            "duration_ms": out_event["duration_ms"],
            "is_error": False,
            "agent_name": "code-reviewer",
        }

    async def test_stream_tool_events_task_command_output_len_and_no_timeout(self) -> None:
        mock_runtime = MagicMock()

        async def slow_task_handler(_req: object) -> Command[Any]:
            await asyncio.sleep(0.03)
            return Command(update={"messages": [AIMessage(content="subagent final report")]})

        req = ToolCallRequest(
            tool_call={
                "name": "task",
                "args": {"subagent_type": "analyst"},
                "id": "call-2d",
            },
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=0.001):
            res = await _stream_tool_events(req, slow_task_handler)

        assert isinstance(res, Command)
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert out_event["name"] == "task"
        assert out_event["call_id"] == "call-2d"
        assert out_event["output_len"] == len("subagent final report")
        assert isinstance(out_event["duration_ms"], int)
        assert out_event["duration_ms"] >= 0
        assert out_event["is_error"] is False

    async def test_stream_tool_events_timeout_returns_tool_message(self) -> None:
        async def slow_handler(_req: object) -> str:
            await asyncio.sleep(0.5)
            return "done"

        mock_runtime = MagicMock()
        req = ToolCallRequest(
            tool_call={"name": "slow_tool", "args": {}, "id": "call-3"},
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=0.01):
            result = await _stream_tool_events(req, slow_handler)

        assert result.tool_call_id == "call-3"
        assert result.name == "slow_tool"
        assert result.status == "error"
        assert "timed out after 0.01s" in result.content
        assert mock_runtime.stream_writer.call_count == 2
        call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert call_event == {"type": "tool_call", "name": "slow_tool", "call_id": "call-3"}
        assert out_event["type"] == "tool_output"
        assert out_event["name"] == "slow_tool"
        assert out_event["call_id"] == "call-3"
        assert out_event["is_error"] is True
        assert isinstance(out_event["duration_ms"], int)
        assert out_event["duration_ms"] >= 0

    def test_resolve_tool_timeout_respects_execute_timeout_arg(self) -> None:
        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=30):
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": 60}) == 65.0
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": 10}) == 30
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": 0}) == 30
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": -5}) == 30
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": True}) == 30
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": float("inf")}) == 30
            assert _resolve_tool_timeout("execute", {"command": "pytest", "timeout": "60"}) == 30
            assert _resolve_tool_timeout("read_file", {"file_path": "/a.py", "timeout": 120}) == 30

    async def test_stream_tool_events_execute_extends_deadline(self) -> None:
        async def slow_execute(_req: object) -> str:
            await asyncio.sleep(0.03)
            return "executed"

        mock_runtime = MagicMock()
        req = ToolCallRequest(
            tool_call={"name": "execute", "args": {"command": "sleep 0.03", "timeout": 1}, "id": "call-exec"},
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=0.005):
            result = await _stream_tool_events(req, slow_execute)

        assert result == "executed"
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert out_event["is_error"] is False

    async def test_stream_tool_events_detects_error_results(self) -> None:
        async def error_msg_handler(_req: object) -> ToolMessage:
            return ToolMessage(content="No RAG database loaded.", tool_call_id="call-err-msg", status="error")

        async def ok_msg_handler(_req: object) -> ToolMessage:
            return ToolMessage(content="ok", tool_call_id="call-ok-msg", status="success")

        async def error_command_handler(_req: object) -> Command[Any]:
            return Command(
                update={"messages": [ToolMessage(content="boom", tool_call_id="call-err-cmd", status="error")]}
            )

        for call_id, handler, expected_error in (
            ("call-err-msg", error_msg_handler, True),
            ("call-ok-msg", ok_msg_handler, False),
            ("call-err-cmd", error_command_handler, True),
        ):
            mock_runtime = MagicMock()
            req = ToolCallRequest(
                tool_call={"name": "rag_search", "args": {"query": "missing db"}, "id": call_id},
                tool=None,
                state={},
                runtime=mock_runtime,
            )
            with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
                await _stream_tool_events(req, handler)

            call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
            out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
            assert call_event == {
                "type": "tool_call",
                "name": "rag_search",
                "call_id": call_id,
                "summary": "missing db",
            }
            assert out_event["type"] == "tool_output"
            assert out_event["name"] == "rag_search"
            assert out_event["call_id"] == call_id
            assert isinstance(out_event["duration_ms"], int)
            assert out_event["duration_ms"] >= 0
            assert out_event["is_error"] is expected_error

    async def test_stream_tool_events_exception_emits_error_output_and_reraises(self) -> None:
        async def failing_handler(_req: object) -> str:
            raise TimeoutError("inner socket timeout")

        mock_runtime = MagicMock()
        req = ToolCallRequest(
            tool_call={"name": "fetch_url", "args": {}, "id": "call-4"},
            tool=None,
            state={},
            runtime=mock_runtime,
        )

        with (
            patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5),
            pytest.raises(TimeoutError, match="inner socket timeout"),
        ):
            await _stream_tool_events(req, failing_handler)

        assert mock_runtime.stream_writer.call_count == 2
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert out_event["type"] == "tool_output"
        assert out_event["name"] == "fetch_url"
        assert out_event["call_id"] == "call-4"
        assert out_event["output_len"] == 0
        assert out_event["is_error"] is True

    async def test_stream_tool_events_lets_graph_interrupt_and_cancelled_pass_without_output(self) -> None:
        async def interrupt_handler(_req: object) -> str:
            raise GraphInterrupt((Interrupt(value={"action_requests": []}),))

        async def cancel_handler(_req: object) -> str:
            raise asyncio.CancelledError

        for exc_type, handler in ((GraphInterrupt, interrupt_handler), (asyncio.CancelledError, cancel_handler)):
            mock_runtime = MagicMock()
            req = ToolCallRequest(
                tool_call={"name": "write_file", "args": {"file_path": "/a.txt"}, "id": "call-ctrl"},
                tool=None,
                state={},
                runtime=mock_runtime,
            )
            with (
                patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5),
                pytest.raises(exc_type),
            ):
                await _stream_tool_events(req, handler)
            assert mock_runtime.stream_writer.call_count == 1
            assert mock_runtime.stream_writer.call_args_list[0][0][0]["type"] == "tool_call"

    async def test_rag_search_uninitialized_returns_error_tool_message(self) -> None:
        set_rag_manager(None)
        res = await rag_search.ainvoke(_rag_tool_call("test", call_id="rag-uninit"))
        assert isinstance(res, ToolMessage)
        assert res.status == "error"
        assert res.tool_call_id == "rag-uninit"
        assert "No RAG database loaded" in str(res.content)

    async def test_rag_search_no_db_loaded_returns_error_tool_message(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.search = AsyncMock(side_effect=RAGError("No RAG database loaded. Use /rag load <name> first."))
        set_rag_manager(mock_mgr)

        res = await rag_search.ainvoke(_rag_tool_call("test", call_id="rag-err"))
        assert isinstance(res, ToolMessage)
        assert res.status == "error"
        assert res.tool_call_id == "rag-err"
        assert "No RAG database loaded" in str(res.content)

    async def test_rag_search_success_displays_source_path(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.current_database = "my_docs"
        mock_mgr.search = AsyncMock(
            return_value=[
                {
                    "content": "Python is a programming language.",
                    "filename": "guide.md",
                    "source": "/docs/python/guide.md",
                    "score": 0.95,
                }
            ]
        )
        set_rag_manager(mock_mgr)

        res = await rag_search.ainvoke(_rag_tool_call("python", call_id="rag-ok"))
        assert isinstance(res, ToolMessage)
        assert res.status == "success"
        assert "Python is a programming language." in str(res.content)
        assert "/docs/python/guide.md" in str(res.content)

    def test_runtime_tool_state_reset(self) -> None:
        set_tool_timeout(45)
        set_rag_manager(MagicMock())
        set_active_thread_id("thread-xyz")
        assert get_tool_timeout() == 45
        assert get_rag_manager() is not None
        assert get_active_thread_id() == "thread-xyz"

        reset_tool_state()
        assert get_tool_timeout() == 30
        assert get_rag_manager() is None
        assert get_active_thread_id() == ""

    async def test_live_memory_middleware_reloads_on_every_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            mem_file.write_text("initial memory", encoding="utf-8")
            backend = FilesystemBackend(root_dir=Path(tmpdir), virtual_mode=True)
            mw = LiveMemoryMiddleware(backend=backend, sources=["/MEMORY.md"])
            assert mw.name == "MemoryMiddleware"

            runtime = MagicMock()
            config: Any = {}

            first = mw.before_agent(cast(Any, {}), runtime, config)
            assert first is not None
            assert first["memory_contents"] == {"/MEMORY.md": "initial memory"}

            mem_file.write_text("updated sync memory", encoding="utf-8")
            second = mw.before_agent(cast(Any, {"memory_contents": first["memory_contents"]}), runtime, config)
            assert second is not None
            assert second["memory_contents"] == {"/MEMORY.md": "updated sync memory"}

            mem_file.write_text("updated async memory", encoding="utf-8")
            third = await mw.abefore_agent(
                cast(Any, {"memory_contents": second["memory_contents"]}),
                runtime,
                config,
            )
            assert third is not None
            assert third["memory_contents"] == {"/MEMORY.md": "updated async memory"}

    async def test_stream_tool_events_uses_hitl_edited_action_for_summary_agent_and_timeout(self) -> None:
        mock_runtime = MagicMock()
        mock_runtime.config = {"metadata": {}}

        async def slow_edited_execute(_req: object) -> str:
            await asyncio.sleep(0.03)
            return "edited ok"

        req = ToolCallRequest(
            tool_call={
                "name": "execute",
                "args": {"command": "rm -rf /tmp/bad", "timeout": 0},
                "id": "call-edited-exec",
            },
            tool=None,
            state={
                "hitl_edited_tool_calls": {
                    "call-edited-exec": {
                        "name": "execute",
                        "args": {"command": "pytest -q", "timeout": 1},
                    }
                }
            },
            runtime=mock_runtime,
        )

        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=0.005):
            res = await _stream_tool_events(req, slow_edited_execute)

        assert res == "edited ok"
        call_event = mock_runtime.stream_writer.call_args_list[0][0][0]
        out_event = mock_runtime.stream_writer.call_args_list[1][0][0]
        assert call_event == {
            "type": "tool_call",
            "name": "execute",
            "call_id": "call-edited-exec",
            "summary": "pytest -q",
        }
        assert out_event["name"] == "execute"
        assert out_event["is_error"] is False

        # Edited task subagent_type updates agent_name attribution
        mock_runtime_task = MagicMock()
        mock_runtime_task.config = {"metadata": {}}

        async def fast_task(_req: object) -> str:
            return "done"

        task_req = ToolCallRequest(
            tool_call={
                "name": "task",
                "args": {"subagent_type": "original_worker"},
                "id": "call-edited-task",
            },
            tool=None,
            state={
                "hitl_edited_tool_calls": {
                    "call-edited-task": {
                        "name": "task",
                        "args": {"subagent_type": "edited_worker"},
                    }
                }
            },
            runtime=mock_runtime_task,
        )
        with patch("ollama_agent.agent.middleware.get_tool_timeout", return_value=5):
            await _stream_tool_events(task_req, fast_task)

        task_call_ev = mock_runtime_task.stream_writer.call_args_list[0][0][0]
        task_out_ev = mock_runtime_task.stream_writer.call_args_list[1][0][0]
        assert task_call_ev["agent_name"] == "edited_worker"
        assert task_out_ev["agent_name"] == "edited_worker"
