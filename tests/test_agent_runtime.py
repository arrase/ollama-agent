from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from collections.abc import AsyncIterator, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.middleware.filesystem import _check_fs_permission
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from ollama_agent.agent.agent import AgentRuntime, _prepare_instructions
from ollama_agent.agent.builtin_tools import ask_user, rag_search, set_rag_manager
from ollama_agent.agent.hitl import (
    DEFAULT_ALLOWED_DECISIONS,
    build_fs_interrupt_configs,
    build_interrupt_config,
    describe_tool_call,
    expand_read_only_patterns,
    is_denied_write_call,
    is_safe_command,
)
from ollama_agent.agent.middleware import LiveMemoryMiddleware, _stream_tool_events, stream_tool_events_mw
from ollama_agent.core.prompt_processor import PromptProcessingError
from ollama_agent.rag import RAGError
from ollama_agent.settings.config import (
    HITLSettings,
    ModelSettings,
    RuntimeSettings,
    Settings,
    SubAgentMCPServer,
    SubAgentSettings,
)
from ollama_agent.streaming import build_decision, build_resume_payload, parse_interrupts

_DEFAULT_INSTRUCTIONS = (
    resources.files("ollama_agent.settings")
    .joinpath("prompts/default_instructions.md")
    .read_text(encoding="utf-8")
    .strip()
)


class _FakeToolChatModel(GenericFakeChatModel):
    """Minimal GenericFakeChatModel subclass supporting bind_tools for DeepAgents integration tests."""

    def bind_tools(
        self,
        tools: Sequence[object],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        _ = tools, tool_choice, kwargs
        return self


class TestAgentRuntimeComponents(unittest.IsolatedAsyncioTestCase):
    """Unit tests for agent helpers, middleware, subagents, and builtin tools."""

    def setUp(self) -> None:
        set_rag_manager(None)

    def tearDown(self) -> None:
        set_rag_manager(None)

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
            # Verify stream_writer was called for tool_call and tool_output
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

    async def test_stream_tool_events_detects_error_results(self) -> None:
        async def error_dict_handler(_req: object) -> dict[str, Any]:
            return {"success": False, "error": "No RAG database loaded"}

        async def ok_dict_handler(_req: object) -> dict[str, Any]:
            return {"success": True, "context": "ok"}

        async def error_command_handler(_req: object) -> Command[Any]:
            return Command(
                update={"messages": [ToolMessage(content="boom", tool_call_id="call-err-cmd", status="error")]}
            )

        for call_id, handler, expected_error in (
            ("call-err-dict", error_dict_handler, True),
            ("call-ok-dict", ok_dict_handler, False),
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

    async def test_stream_tool_events_inner_timeout_error_propagates(self) -> None:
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

    async def test_rag_search_uninitialized(self) -> None:
        set_rag_manager(None)
        res = await rag_search.ainvoke({"query": "test"})
        assert not res["success"]
        assert "No RAG database loaded" in res["error"]

    async def test_rag_search_no_db_loaded(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.search = AsyncMock(side_effect=RAGError("No RAG database loaded. Use /rag load <name> first."))
        set_rag_manager(mock_mgr)

        res = await rag_search.ainvoke({"query": "test"})
        assert not res["success"]
        assert "No RAG database loaded" in res["error"]

    async def test_rag_search_success(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.current_database = "my_docs"
        mock_mgr.search = AsyncMock(
            return_value=[
                {
                    "content": "Python is a programming language.",
                    "filename": "guide.md",
                    "source": "/docs/guide.md",
                    "score": 0.95,
                    "chunk_index": 0,
                }
            ]
        )
        set_rag_manager(mock_mgr)

        res = await rag_search.ainvoke({"query": "python"})
        assert res["success"]
        assert "Python is a programming language." in res["context"]
        assert "guide.md" in res["context"]

    async def test_agent_runtime_lifecycle(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        with patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())) as mock_bg:
            set_rag_manager(None)
            await runtime.reload()
            assert runtime.graph is not None
            mock_bg.assert_awaited_once()

        with patch("ollama_agent.agent.agent.save_settings"), patch.object(AgentRuntime, "reload", AsyncMock()):
            await runtime.set_model("qwen3:32b")
            assert runtime.settings.model.name == "qwen3:32b"

            await runtime.set_reasoning_effort("high")
            assert runtime.settings.model.reasoning_effort == "high"

            with pytest.raises(ValueError):
                await runtime.set_reasoning_effort("")

        await runtime.aclose()

    async def test_agent_runtime_rag_active_instructions_and_tools(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        mock_mgr = MagicMock()
        mock_mgr.current_database = "active_docs"
        set_rag_manager(mock_mgr)

        # Test instructions and tool injection in _build_graph
        with (
            patch(
                "ollama_agent.agent.agent.load_instructions",
                return_value=(
                    "base\n{% if runtime.allow_traversal %}fs_traversal{% else %}fs_sandbox{% endif %}\n"
                    "rag_policy_content"
                ),
            ),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=MagicMock(num_ctx=8192))),
            patch("ollama_agent.agent.agent.create_summarization_tool_middleware", return_value=MagicMock()),
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent.create_deep_agent") as mock_cda,
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()
            kwargs = mock_cda.call_args.kwargs
            assert "rag_policy_content" in kwargs["system_prompt"]
            assert "fs_sandbox" in kwargs["system_prompt"]
            assert rag_search in kwargs["tools"]
            assert kwargs["skills"] == (("/system_skills/", "Built-in"), ("/skills/", "User"))

        # When RAG is inactive, rag_search is not present
        mock_mgr.current_database = None
        with (
            patch("ollama_agent.agent.agent.load_instructions", return_value="base"),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=MagicMock(num_ctx=8192))),
            patch("ollama_agent.agent.agent.create_summarization_tool_middleware", return_value=MagicMock()),
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent.create_deep_agent") as mock_cda,
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()
            kwargs = mock_cda.call_args.kwargs
            assert rag_search not in kwargs["tools"]

        set_rag_manager(None)
        await runtime.aclose()

    def test_prepare_instructions_allow_traversal_true(self) -> None:
        settings = Settings()
        settings.runtime.allow_traversal = True
        with patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS):
            instructions = _prepare_instructions(settings)
        assert "You have full access to the host filesystem" in instructions
        assert "operate on a virtual root" not in instructions
        assert "Working Directory" in instructions

    def test_prepare_instructions_allow_traversal_false(self) -> None:
        settings = Settings()
        settings.runtime.allow_traversal = False
        with patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS):
            instructions = _prepare_instructions(settings)
        assert "operate on a virtual root" in instructions
        assert "You have full access to the host filesystem" not in instructions
        assert "Working Directory" in instructions
        assert "Shell paths vs. virtual paths" in instructions
        assert "never via shell commands" not in instructions

    def test_prepare_instructions_context_variables(self) -> None:
        settings = Settings(
            model=ModelSettings(name="test-model"),
            runtime=RuntimeSettings(allow_traversal=True),
        )
        custom_template = (
            "Model: {{ model.name }}\n"
            "Traversal: {{ runtime.allow_traversal }}\n"
            "RAG Top K: {{ rag.default_top_k }}\n"
            "Settings Model: {{ settings.model.name }}\n"
            "RAG Active: {{ rag_active }}\n"
            "RAG DB: {{ rag_database }}"
        )
        with patch("ollama_agent.agent.agent.load_instructions", return_value=custom_template):
            instructions = _prepare_instructions(settings)
            assert "Model: test-model" in instructions
            assert "Traversal: True" in instructions
            assert "RAG Top K: 5" in instructions
            assert "Settings Model: test-model" in instructions
            assert "RAG Active: False" in instructions
            assert "RAG DB: " in instructions

    def test_prepare_instructions_rag_inactive(self) -> None:
        settings = Settings()
        set_rag_manager(None)
        with patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS):
            instructions = _prepare_instructions(settings)
        assert "# RAG POLICY" not in instructions

    def test_prepare_instructions_rag_active(self) -> None:
        settings = Settings()
        mock_mgr = MagicMock()
        mock_mgr.current_database = "knowledge_base"
        set_rag_manager(mock_mgr)
        with patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS):
            instructions = _prepare_instructions(settings)
        assert "# RAG POLICY" in instructions
        assert "('knowledge_base')" in instructions

    async def test_agent_runtime_run_streamed(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(*_args: object, **_kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            yield (), "custom", {"type": "tool_call", "name": "test_tool"}
            ai_chunk = MagicMock(type="ai", content="Hello response", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_state = MagicMock(interrupts=[])
        mock_graph.aget_state = AsyncMock(return_value=mock_state)
        runtime.graph = mock_graph

        events = [event async for event in runtime.run_streamed("Hello agent")]

        assert len(events) == 2
        assert events[0] == {"type": "tool_call", "name": "test_tool"}
        assert events[1] == {"type": "text_delta", "content": "Hello response"}

    async def test_agent_runtime_run_streamed_flushes_before_tool_call_and_filters_subagent_chunks(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(*_args: object, **kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            assert kwargs.get("subgraphs") is True
            # Partial tag "<th" stays buffered in ThinkTagParser until flushed before tool_call
            c1 = MagicMock(type="ai", content="Before <th", additional_kwargs={}, response_metadata={})
            yield (), "messages", (c1, {"langgraph_node": "model"})
            yield (), "custom", {"type": "tool_call", "name": "task", "agent_name": "worker"}
            # Subagent LLM chunk from subgraph namespace must be ignored even with langgraph_node="model"
            sub_chunk = MagicMock(
                type="ai",
                content="Subagent internal token",
                additional_kwargs={},
                response_metadata={"prompt_eval_count": 999, "eval_count": 1},
            )
            yield ("tools:sub-1",), "messages", (sub_chunk, {"langgraph_node": "model"})
            # Subagent custom tool events from subgraph namespace must be surfaced
            yield ("tools:sub-1",), "custom", {"type": "tool_call", "name": "read_file", "agent_name": "worker"}
            yield ("tools:sub-1",), "custom", {"type": "tool_output", "output_len": 42, "agent_name": "worker"}
            # Main agent tools node ToolMessage must also be ignored
            tool_msg = MagicMock(type="tool", content="done", additional_kwargs={}, response_metadata={})
            yield (), "messages", (tool_msg, {"langgraph_node": "tools"})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
        runtime.graph = mock_graph

        events = [e async for e in runtime.run_streamed("Hello")]
        assert events == [
            {"type": "text_delta", "content": "Before "},
            {"type": "text_delta", "content": "<th"},
            {"type": "tool_call", "name": "task", "agent_name": "worker"},
            {"type": "tool_call", "name": "read_file", "agent_name": "worker"},
            {"type": "tool_output", "output_len": 42, "agent_name": "worker"},
        ]
        assert runtime.last_context_tokens == 0

    async def test_agent_runtime_run_streamed_emits_mention_warnings(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(*_args: object, **_kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            for _ in ():
                yield (), "messages", (MagicMock(), {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
        runtime.graph = mock_graph

        with patch(
            "ollama_agent.agent.agent.process_prompt_mentions",
            return_value=("cleaned prompt", [], ["Skipped binary file foo.bin"]),
        ):
            events = [e async for e in runtime.run_streamed("@foo.bin")]

        assert events == [{"type": "warning", "content": "Skipped binary file foo.bin"}]

    async def test_agent_runtime_run_streamed_hide_reasoning(self) -> None:
        for effort, expected_hidden in [
            ("hide", True),
            ("HIDE", True),
            ("disabled", True),
            ("false", True),
            ("0", True),
            ("off", True),
            ("high", False),
            ("default", False),
            ("low", False),
        ]:
            settings = Settings()
            settings.model.reasoning_effort = effort
            runtime = AgentRuntime(settings=settings)

            captured_hide: list[bool] = []

            class DummyParser:
                hide_flags = captured_hide

                def process_chunk(self, _chunk: object, *, hide_reasoning: bool = False) -> list[Any]:
                    self.hide_flags.append(hide_reasoning)
                    return []

                def flush(self, *, hide_reasoning: bool = False) -> list[Any]:
                    _ = hide_reasoning
                    return []

            mock_graph = MagicMock()

            async def mock_astream(
                *_args: object, **_kwargs: object
            ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
                yield (), "messages", (MagicMock(type="ai", response_metadata={}), {})

            mock_graph.astream = mock_astream
            mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
            runtime.graph = mock_graph

            with patch("ollama_agent.agent.agent.ThinkTagParser", DummyParser):
                async for _ in runtime.run_streamed("Test"):
                    pass

            assert captured_hide == [expected_hidden], f"Failed for effort={effort}"

    async def test_agent_runtime_run_streamed_interrupt(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)
        root_intr = MagicMock(id="intr-root", value={"action_requests": [{"name": "write_file"}]})
        sub_intr = MagicMock(id="intr-sub", value={"action_requests": [{"name": "execute"}]})

        async def mock_astream(*_args: object, **kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            assert kwargs.get("stream_mode") == ["messages", "custom", "updates"]
            ai_chunk = MagicMock(type="ai", content="Checking...", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})
            # Subgraph updates should be ignored; only root namespace interrupts are surfaced.
            yield ("tools:sub-1",), "updates", {"__interrupt__": (sub_intr,)}
            yield (), "updates", {"__interrupt__": (root_intr,)}

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_graph.aget_state = AsyncMock()
        runtime.graph = mock_graph

        events = [event async for event in runtime.run_streamed("Do write")]

        assert len(events) == 2
        assert events[0] == {"type": "text_delta", "content": "Checking..."}
        assert events[1] == {"type": "interrupt", "interrupts": (root_intr,)}
        mock_graph.aget_state.assert_not_awaited()

    async def test_agent_runtime_run_streamed_command_input(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(
            inputs: object, *_args: object, **_kwargs: object
        ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            assert isinstance(inputs, Command)
            ai_chunk = MagicMock(type="ai", content="Resumed", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_state = MagicMock(interrupts=[])
        mock_graph.aget_state = AsyncMock(return_value=mock_state)
        runtime.graph = mock_graph

        cmd: Command[Any] = Command(resume={"decisions": [{"type": "approve"}]})
        events = [event async for event in runtime.run_streamed(cmd)]

        assert len(events) == 1
        assert events[0] == {"type": "text_delta", "content": "Resumed"}

    async def test_agent_runtime_run_streamed_prompt_error(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)
        mock_graph = MagicMock()
        runtime.graph = mock_graph

        with patch(
            "ollama_agent.agent.agent.process_prompt_mentions",
            side_effect=PromptProcessingError("Invalid file mention"),
        ):
            events = [event async for event in runtime.run_streamed("@nonexistent_mention")]

            assert len(events) == 1
            assert events[0]["type"] == "error"
            assert "Invalid file mention" in events[0]["content"]

    async def test_agent_runtime_run_streamed_external_mention_blocked_no_traversal(self) -> None:
        settings = Settings()
        settings.runtime.allow_traversal = False
        runtime = AgentRuntime(settings=settings)
        mock_graph = MagicMock()
        runtime.graph = mock_graph

        with tempfile.TemporaryDirectory() as tmpdir:
            outside_file = Path(tmpdir) / "secret.txt"
            outside_file.write_text("secret_data", encoding="utf-8")

            events = [event async for event in runtime.run_streamed(f"Analyze @{outside_file}")]

            assert len(events) == 1
            assert events[0]["type"] == "error"
            assert "Access to path outside working directory is not allowed" in events[0]["content"]

    async def test_agent_runtime_run_streamed_external_mention_allowed_with_traversal(self) -> None:
        settings = Settings()
        settings.runtime.allow_traversal = True
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(
            _inputs: object, *_args: object, **_kwargs: object
        ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            ai_chunk = MagicMock(type="ai", content="Done", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_state = MagicMock(interrupts=[])
        mock_graph.aget_state = AsyncMock(return_value=mock_state)
        runtime.graph = mock_graph

        with tempfile.TemporaryDirectory() as tmpdir:
            outside_file = Path(tmpdir) / "secret.txt"
            outside_file.write_text("secret_data", encoding="utf-8")

            events = [event async for event in runtime.run_streamed(f"Analyze @{outside_file}")]

            assert len(events) == 1
            assert events[0]["type"] == "text_delta"
            assert events[0]["content"] == "Done"

    async def test_count_effective_tokens_without_and_with_summary(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)
        mock_graph = MagicMock()

        # Without summarization event
        msg1 = HumanMessage(content="Hello")
        msg2 = AIMessage(content="World")
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(values={"messages": [msg1, msg2]}))
        runtime.graph = mock_graph

        count = await runtime.count_effective_tokens("thread-1")
        assert count > 0

        # With summarization event
        summary_msg = HumanMessage(content="Summary of earlier conversation")
        mock_graph.aget_state = AsyncMock(
            return_value=MagicMock(
                values={
                    "messages": [msg1, msg2],
                    "_summarization_event": {
                        "cutoff_index": 1,
                        "summary_message": summary_msg,
                    },
                }
            )
        )
        count_with_summary = await runtime.count_effective_tokens("thread-1")
        assert count_with_summary > 0

    async def test_sqlite_checkpointer_initializes_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "history.db"
            runtime = AgentRuntime(settings=Settings())
            with patch("ollama_agent.agent.agent.HISTORY_DB_PATH", db_path):
                saver = await runtime._sqlite_checkpointer()
                assert saver is not None
                assert db_path.exists()

                conn = sqlite3.connect(str(db_path))
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = {row[0] for row in cursor.fetchall()}
                conn.close()

                assert "writes" in tables
                assert "checkpoints" in tables
            await runtime.aclose()

    async def test_checkpointer_persists_across_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "history.db"
            runtime = AgentRuntime(settings=Settings())
            with (
                patch("ollama_agent.agent.agent.HISTORY_DB_PATH", db_path),
                patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
            ):
                cp1 = await runtime._sqlite_checkpointer()
                assert cp1 is not None
                await runtime.reload()
                cp2 = await runtime._sqlite_checkpointer()
                assert cp1 is cp2
                assert cp2.conn is not None
            await runtime.aclose()
            assert runtime._checkpointer is None

    async def test_checkpointer_reusable_after_aclose(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "history.db"
            runtime = AgentRuntime(settings=Settings())
            with patch("ollama_agent.agent.agent.HISTORY_DB_PATH", db_path):
                cp1 = await runtime._sqlite_checkpointer()
                assert cp1 is not None
                await runtime.aclose()
                assert runtime._checkpointer is None
                # Ensure runtime can be re-used with a newly opened checkpointer stack
                cp2 = await runtime._sqlite_checkpointer()
                assert cp2 is not None
                assert cp1 is not cp2
                await runtime.aclose()

    async def test_agent_runtime_set_context_window(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        with (
            patch.object(AgentRuntime, "reload", AsyncMock()) as mock_reload,
            patch("ollama_agent.agent.agent.save_settings") as mock_save,
        ):
            await runtime.set_context_window(16384)
            assert runtime.settings.model.context_window == 16384
            mock_save.assert_called_once_with(runtime.settings)
            mock_reload.assert_awaited_once()

            await runtime.set_context_window("max")
            ctx_window: int | str = runtime.settings.model.context_window
            assert ctx_window == "max"

    async def test_build_graph_mcp_tools_and_subagent_mcp_tools_in_interrupt_on(self) -> None:
        settings = Settings()
        settings.subagents = [
            SubAgentSettings(
                name="mcp_subagent",
                description="Subagent with MCP",
                system_prompt="Subagent prompt.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            )
        ]
        runtime = AgentRuntime(settings=settings)

        mock_main_mcp_tool = MagicMock()
        mock_main_mcp_tool.name = "main_fetch"
        mock_sub_mcp_tool = MagicMock()
        mock_sub_mcp_tool.name = "git_diff"

        with (
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=MagicMock(num_ctx=8192))),
            patch(
                "ollama_agent.agent.subagents.create_ollama_chat_model", AsyncMock(return_value=MagicMock(num_ctx=8192))
            ),
            patch("ollama_agent.agent.agent.create_summarization_tool_middleware", return_value=MagicMock()),
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[mock_main_mcp_tool])),
            patch(
                "ollama_agent.agent.subagents.load_subagent_mcp_tools",
                AsyncMock(return_value=[mock_sub_mcp_tool]),
            ),
            patch("ollama_agent.agent.agent.create_deep_agent") as mock_cda,
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()

            kwargs = mock_cda.call_args.kwargs
            interrupt_on = kwargs["interrupt_on"]

            # Main agent interrupt_on
            expected_main = {"main_fetch", "execute", "write_file", "edit_file", "delete", "ask_user"}
            assert expected_main <= set(interrupt_on)
            assert interrupt_on["main_fetch"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["delete"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["ask_user"]["allowed_decisions"] == ["respond"]
            assert ask_user in kwargs["tools"]

            # Subagent interrupt_on
            subagents = kwargs["subagents"]
            assert len(subagents) == 2
            sub_spec = subagents[0]
            assert len(sub_spec["middleware"]) == 2
            assert sub_spec["middleware"][0] is stream_tool_events_mw
            assert isinstance(sub_spec["middleware"][1], LiveMemoryMiddleware)
            sub_interrupt_on = sub_spec["interrupt_on"]
            expected_sub = {"git_diff", "execute", "write_file", "edit_file", "delete", "ask_user"}
            assert expected_sub <= set(sub_interrupt_on)
            assert sub_interrupt_on["git_diff"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)

            gp_spec = subagents[1]
            assert gp_spec["name"] == "general-purpose"
            assert len(gp_spec["middleware"]) == 2
            assert gp_spec["middleware"][0] is stream_tool_events_mw
            assert isinstance(gp_spec["middleware"][1], LiveMemoryMiddleware)
            assert "tools" not in gp_spec
            assert "interrupt_on" not in gp_spec

            # When predicate: normal HITL
            req_main = MagicMock(tool_call={"name": "main_fetch"})
            req_sub = MagicMock(tool_call={"name": "git_diff"})
            assert interrupt_on["main_fetch"]["when"](req_main)
            assert sub_interrupt_on["git_diff"]["when"](req_sub)

            # When predicate: YOLO mode
            runtime.yolo_mode = True
            assert not interrupt_on["main_fetch"]["when"](req_main)
            assert not sub_interrupt_on["git_diff"]["when"](req_sub)

            # When predicate: auto_approved_tools
            runtime.yolo_mode = False
            runtime.auto_approved_tools.add("main_fetch")
            assert not interrupt_on["main_fetch"]["when"](req_main)
            assert sub_interrupt_on["git_diff"]["when"](req_sub)
            runtime.auto_approved_tools.add("git_diff")
            assert not sub_interrupt_on["git_diff"]["when"](req_sub)

        await runtime.aclose()

    async def test_live_memory_middleware_reloads_on_every_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            mem_file.write_text("initial memory", encoding="utf-8")
            backend = FilesystemBackend(root_dir=Path(tmpdir), virtual_mode=True)
            mw = LiveMemoryMiddleware(backend=backend, sources=["/MEMORY.md"])
            assert mw.name == "MemoryMiddleware"

            runtime = MagicMock()
            config: Any = {}

            first = mw.before_agent(cast("Any", {}), runtime, config)
            assert first is not None
            assert first["memory_contents"] == {"/MEMORY.md": "initial memory"}

            mem_file.write_text("updated sync memory", encoding="utf-8")
            second = mw.before_agent(cast("Any", {"memory_contents": first["memory_contents"]}), runtime, config)
            assert second is not None
            assert second["memory_contents"] == {"/MEMORY.md": "updated sync memory"}

            mem_file.write_text("updated async memory", encoding="utf-8")
            third = await mw.abefore_agent(
                cast("Any", {"memory_contents": second["memory_contents"]}),
                runtime,
                config,
            )
            assert third is not None
            assert third["memory_contents"] == {"/MEMORY.md": "updated async memory"}

    def test_prepare_stream_inputs(self) -> None:
        runtime = AgentRuntime(settings=Settings())

        inputs, warnings = runtime._prepare_stream_inputs("Hello")
        assert warnings == []
        assert isinstance(inputs, dict)
        assert inputs["messages"] == [{"role": "user", "content": "Hello"}]
        assert "skills_metadata" in inputs
        assert inputs["skills_metadata"] is None
        assert "pinned_skills" not in inputs

        pinned_inputs, pinned_warnings = runtime._prepare_stream_inputs(
            "Create a skill", pinned_skills=("skill-creator",)
        )
        assert pinned_warnings == []
        assert isinstance(pinned_inputs, dict)
        assert pinned_inputs["skills_metadata"] is None
        assert pinned_inputs["pinned_skills"] == ["skill-creator"]

        cmd: Command[Any] = Command(resume={"decisions": [{"type": "approve"}]})
        cmd_inputs, cmd_warnings = runtime._prepare_stream_inputs(cmd, pinned_skills=("skill-creator",))
        assert cmd_inputs is cmd
        assert cmd_warnings == []

    async def test_skills_live_reload_and_pinning_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            skills_dir = root / "skills"
            (skills_dir / "alpha").mkdir(parents=True)
            (skills_dir / "alpha" / "SKILL.md").write_text(
                "---\nname: alpha\ndescription: Alpha skill\n---\n\nAlpha instructions body.\n",
                encoding="utf-8",
            )
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)
            model = _FakeToolChatModel(messages=iter([AIMessage(content="Turn 1"), AIMessage(content="Turn 2")]))
            graph = create_deep_agent(
                model=model,
                backend=backend,
                skills=["/skills/"],
                checkpointer=MemorySaver(),
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="live-reload-thread")
            runtime.graph = graph
            config: Any = {"configurable": {"thread_id": runtime.thread_id}}

            # Turn 1: discovers initial skill on disk
            _ = [e async for e in runtime.run_streamed("Turn 1 prompt")]
            state_t1 = await graph.aget_state(config)
            assert [s["name"] for s in state_t1.values["skills_metadata"]] == ["alpha"]

            # Write a new skill to disk between turns on the same thread
            (skills_dir / "beta").mkdir(parents=True)
            (skills_dir / "beta" / "SKILL.md").write_text(
                "---\nname: beta\ndescription: Beta skill\n---\n\nBeta instructions body.\n",
                encoding="utf-8",
            )

            # Turn 2: live-reloads new skill and pins 'alpha' via SkillsMiddleware
            _ = [e async for e in runtime.run_streamed("Turn 2 prompt", pinned_skills=("alpha",))]
            state_t2 = await graph.aget_state(config)
            assert sorted(s["name"] for s in state_t2.values["skills_metadata"]) == ["alpha", "beta"]

            pinned_messages = [
                m
                for m in state_t2.values["messages"]
                if isinstance(m, HumanMessage) and m.additional_kwargs.get("lc_source") == "pinned_skill"
            ]
            assert len(pinned_messages) == 1
            assert '<skill name="alpha"' in str(pinned_messages[0].content)
            assert "Alpha instructions body." in str(pinned_messages[0].content)


def _find_interrupt_event(events: list[dict[str, Any]]) -> dict[str, Any]:
    interrupt_events = [e for e in events if e["type"] == "interrupt"]
    assert len(interrupt_events) == 1
    return interrupt_events[0]


def _make_runtime_graph(
    runtime: AgentRuntime,
    model: _FakeToolChatModel,
    *,
    backend: CompositeBackend | FilesystemBackend,
    checkpointer: MemorySaver,
    tools: list[Any] | None = None,
    permissions: list[FilesystemPermission] | None = None,
    active_routes: Sequence[str] = (),
    subagents: list[dict[str, Any]] | None = None,
    include_ask_user: bool = False,
) -> object:
    perm_list = list(permissions or ())
    fs_interrupt_configs = (
        build_fs_interrupt_configs(runtime.settings.hitl, active_routes, backend) if active_routes else None
    )
    interrupt_on = build_interrupt_config(
        [],
        lambda req: runtime._should_interrupt_tool(req, perm_list, backend),
        should_interrupt_ask_user=runtime._should_interrupt_ask_user,
        tool_overrides=runtime.settings.hitl.tools,
        include_ask_user=include_ask_user,
        fs_interrupt_configs=fs_interrupt_configs,
        paused_tool_call_ids=runtime._paused_tool_call_ids,
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "backend": backend,
        "checkpointer": checkpointer,
        "interrupt_on": interrupt_on,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if permissions is not None:
        kwargs["permissions"] = permissions
    if subagents is not None:
        kwargs["subagents"] = subagents
    return create_deep_agent(**kwargs)


class TestHITLPoliciesAndIntegration(unittest.IsolatedAsyncioTestCase):
    """Unit and real DeepAgents end-to-end integration tests for HITL policies."""

    def test_is_safe_command_allows_clean_prefixes_and_blocks_injections(self) -> None:
        prefixes = ["git status", "pytest", "ls"]
        for cmd in ("git status", "git status -s", "pytest tests/test_config.py", "ls -la"):
            assert is_safe_command(cmd, prefixes), f"Expected safe: {cmd!r}"

        unsafe_samples = [
            "",
            "git commit -m 'bad'",
            "git status && rm -rf /",
            "git status; whoami",
            "git status | cat",
            "git status $(id)",
            "git status `id`",
            "git status > out.txt",
            "git status < in.txt",
            "git status\nrm -rf /",
            "git status\rrm -rf /",
            "git status 'unterminated",
            "ls $SECRET",
            "git status --untracked-files=$SECRET",
            "ls ${SECRET}",
            "ls $'foo'",
            "ls \x00",
        ]
        for cmd in unsafe_samples:
            assert not is_safe_command(cmd, prefixes), f"Expected unsafe: {cmd!r}"

        assert not is_safe_command("git status", [])

        settings = Settings()
        settings.hitl.safe_commands = prefixes
        runtime = AgentRuntime(settings=settings)
        backend = FilesystemBackend(root_dir=Path.cwd(), virtual_mode=True)
        safe_req = MagicMock(tool_call={"id": "tc-1", "name": "execute", "args": {"command": "git status -s"}})
        unsafe_req = MagicMock(
            tool_call={"id": "tc-2", "name": "execute", "args": {"command": "git status && rm -rf /"}}
        )
        dollar_req = MagicMock(tool_call={"id": "tc-3", "name": "execute", "args": {"command": "ls $SECRET"}})
        assert not runtime._should_interrupt_tool(safe_req, (), backend)
        assert runtime._should_interrupt_tool(unsafe_req, (), backend)
        assert runtime._should_interrupt_tool(dollar_req, (), backend)

    def test_is_denied_write_call_parity_with_deepagents_and_dotfiles(self) -> None:
        ro = ["/system_skills/**", "/agent/AGENTS.md", "/project/**"]
        perms = [FilesystemPermission(operations=["write"], paths=expand_read_only_patterns(ro), mode="deny")]

        # Must agree 100% with DeepAgents _check_fs_permission (including dotfiles and nested dot-dirs)
        sample_paths = [
            "/system_skills/foo/SKILL.md",
            "/system_skills/.pwned",
            "/project/.env",
            "/project/.git/config",
            "/project/sub/.env",
            "/project/.a/.b/c",
            "/agent/AGENTS.md",
            "/agent/MEMORY.md",
            "/normal.txt",
        ]
        for path in sample_paths:
            fs_denied = _check_fs_permission(perms, "write", path) == "deny"
            hitl_denied = is_denied_write_call("write_file", {"file_path": path}, perms)
            assert hitl_denied == fs_denied, f"Parity mismatch for {path}: fs={fs_denied}, hitl={hitl_denied}"

        assert is_denied_write_call("write_file", {"file_path": "/system_skills/.pwned"}, perms)
        assert is_denied_write_call("write_file", {"file_path": "/project/.env"}, perms)
        assert is_denied_write_call("edit_file", {"file_path": "/project/.git/config"}, perms)
        # Nested dot-dir path allowed by wcmatch must NOT suppress HITL
        assert not is_denied_write_call("write_file", {"file_path": "/project/.a/.b/c"}, perms)
        assert not is_denied_write_call("read_file", {"file_path": "/agent/AGENTS.md"}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "/agent/MEMORY.md"}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "  "}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "/agent/AGENTS.md"}, [])

        with patch(
            "ollama_agent.agent.hitl.get_config",
            return_value={"metadata": {"lc_subagent_tool_call_id": "tc-1", "lc_agent_name": "coder"}},
        ):
            assert describe_tool_call(None, None, None) == "[coder]"
        with patch("ollama_agent.agent.hitl.get_config", return_value={"metadata": {}}):
            assert describe_tool_call(None, None, None) == ""
        with patch("ollama_agent.agent.hitl.get_config", side_effect=RuntimeError("no config")):
            assert describe_tool_call(None, None, None) == ""

        runtime = AgentRuntime(settings=Settings())
        runtime.auto_approved_tools.add("execute")
        runtime._paused_tool_call_ids.add("tc-99")
        runtime.reset_session_approvals()
        assert runtime.auto_approved_tools == set()
        assert runtime._paused_tool_call_ids == set()

    async def test_delete_tool_triggers_interrupt_and_respects_reject_and_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target.txt"
            target.write_text("keep me", encoding="utf-8")

            model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "delete", "args": {"file_path": "/target.txt"}, "id": "del-1"}],
                        ),
                        AIMessage(content="Deletion rejected."),
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "delete", "args": {"file_path": "/target.txt"}, "id": "del-2"}],
                        ),
                        AIMessage(content="Deletion completed."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-delete")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            # Turn 1: reject delete -> file remains untouched
            events_1 = [e async for e in runtime.run_streamed("Delete target")]
            groups_1 = parse_interrupts(_find_interrupt_event(events_1))
            assert len(groups_1) == 1
            assert groups_1[0].actions[0].name == "delete"

            reject_resume = build_resume_payload(groups_1, [[build_decision(groups_1[0].actions[0], "reject")]])
            resumed_1 = [e async for e in runtime.run_streamed(Command(resume=reject_resume))]
            assert target.exists()
            assert any(e["type"] == "text_delta" and "Deletion rejected." in e["content"] for e in resumed_1)

            # Turn 2: approve delete -> file is removed
            events_2 = [e async for e in runtime.run_streamed("Delete target now")]
            groups_2 = parse_interrupts(_find_interrupt_event(events_2))
            approve_resume = build_resume_payload(groups_2, [[build_decision(groups_2[0].actions[0], "approve")]])
            resumed_2 = [e async for e in runtime.run_streamed(Command(resume=approve_resume))]
            assert not target.exists()
            assert any(e["type"] == "text_delta" and "Deletion completed." in e["content"] for e in resumed_2)

    async def test_parallel_subagents_both_interrupt_and_resume_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-parallel-sub")

            def should_interrupt(req: object) -> bool:
                return runtime._should_interrupt_tool(req, (), backend)

            sub_interrupt = build_interrupt_config([], should_interrupt)
            worker_a_model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/a.txt", "content": "from-a"},
                                    "id": "sub-a-write",
                                }
                            ],
                        ),
                        AIMessage(content="worker-a done"),
                    ]
                ),
                disable_streaming=True,
            )
            worker_b_model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/b.txt", "content": "from-b"},
                                    "id": "sub-b-write",
                                }
                            ],
                        ),
                        AIMessage(content="worker-b done"),
                    ]
                ),
                disable_streaming=True,
            )
            main_model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {"description": "Write a.txt", "subagent_type": "worker-a"},
                                    "id": "call-task-a",
                                },
                                {
                                    "name": "task",
                                    "args": {"description": "Write b.txt", "subagent_type": "worker-b"},
                                    "id": "call-task-b",
                                },
                            ],
                        ),
                        AIMessage(content="Both workers finished."),
                    ]
                ),
                disable_streaming=True,
            )
            subagents = [
                {
                    "name": "worker-a",
                    "description": "Writes a.txt",
                    "system_prompt": "Write /a.txt",
                    "model": worker_a_model,
                    "interrupt_on": sub_interrupt,
                },
                {
                    "name": "worker-b",
                    "description": "Writes b.txt",
                    "system_prompt": "Write /b.txt",
                    "model": worker_b_model,
                    "interrupt_on": sub_interrupt,
                },
            ]
            runtime.graph = _make_runtime_graph(
                runtime,
                main_model,
                backend=backend,
                checkpointer=MemorySaver(),
                subagents=subagents,
            )

            events = [e async for e in runtime.run_streamed("Run both workers")]
            groups = parse_interrupts(_find_interrupt_event(events))
            assert len(groups) == 2
            assert groups[0].interrupt_id != groups[1].interrupt_id
            assert {g.actions[0].agent_name for g in groups} == {"worker-a", "worker-b"}

            # Approve worker-a, reject worker-b — keyed by each interrupt_id
            responses = [
                [build_decision(g.actions[0], "approve" if g.actions[0].agent_name == "worker-a" else "reject")]
                for g in groups
            ]
            resume_map = build_resume_payload(groups, responses)
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Both workers finished." in e["content"] for e in resumed)
            assert (root / "a.txt").read_text(encoding="utf-8") == "from-a"
            assert not (root / "b.txt").exists()

    async def test_yolo_on_during_pending_approval_and_reject_does_not_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/danger.txt", "content": "bad"},
                                    "id": "tc-danger",
                                }
                            ],
                        ),
                        AIMessage(content="Aborted write."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-yolo-race")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events = [e async for e in runtime.run_streamed("Write danger file")]
            groups = parse_interrupts(_find_interrupt_event(events))
            assert "tc-danger" in runtime._paused_tool_call_ids

            # User turns YOLO on while approval is pending, then rejects
            runtime.yolo_mode = True
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "reject")]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Aborted write." in e["content"] for e in resumed)
            assert not (root / "danger.txt").exists()

    async def test_mixed_batch_allow_and_reject_auto_approves_subsequent_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            keep_file = root / "keep.txt"
            keep_file.write_text("safe", encoding="utf-8")

            model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/first.txt", "content": "one"},
                                    "id": "tc-write-1",
                                },
                                {
                                    "name": "delete",
                                    "args": {"file_path": "/keep.txt"},
                                    "id": "tc-del-1",
                                },
                            ],
                        ),
                        AIMessage(content="Turn 1 done."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/second.txt", "content": "two"},
                                    "id": "tc-write-2",
                                }
                            ],
                        ),
                        AIMessage(content="Turn 2 auto-approved."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-mixed-batch")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events_1 = [e async for e in runtime.run_streamed("Write and delete")]
            groups = parse_interrupts(_find_interrupt_event(events_1))
            assert len(groups) == 1
            a1, a2 = groups[0].actions
            assert a1.name == "write_file"
            assert a2.name == "delete"

            decisions = [
                build_decision(a1, "allow"),
                build_decision(a2, "reject"),
            ]
            runtime.auto_approved_tools.add(a1.name)
            resume_map = build_resume_payload(groups, [decisions])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Turn 1 done." in e["content"] for e in resumed)
            assert (root / "first.txt").read_text(encoding="utf-8") == "one"
            assert keep_file.exists()

            # Subsequent write_file call runs automatically without any interrupt
            events_2 = [e async for e in runtime.run_streamed("Write second file")]
            assert not any(e["type"] == "interrupt" for e in events_2)
            assert (root / "second.txt").read_text(encoding="utf-8") == "two"

    async def test_edit_decision_executes_edited_args_and_prepends_edit_notice(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/draft.txt", "content": "original"},
                                    "id": "tc-edit-1",
                                }
                            ],
                        ),
                        AIMessage(content="Edit noted."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-edit")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events = [e async for e in runtime.run_streamed("Write draft")]
            groups = parse_interrupts(_find_interrupt_event(events))
            action = groups[0].actions[0]
            decision = build_decision(
                action,
                "edit",
                edited_args={"file_path": "/draft.txt", "content": "edited by human"},
            )
            resume_map = build_resume_payload(groups, [[decision]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Edit noted." in e["content"] for e in resumed)
            assert (root / "draft.txt").read_text(encoding="utf-8") == "edited by human"

            messages = await runtime.get_thread_messages(runtime.thread_id)
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            assert len(tool_msgs) == 1
            assert "Executed instead: write_file" in str(tool_msgs[0].content)

    async def test_ask_user_respond_yolo_and_non_interactive_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)

            # 1. Interactive + yolo_mode=False -> pauses with respond decision and returns ToolMessage(status="success")
            model_interactive = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "ask_user", "args": {"question": "Which env?"}, "id": "ask-1"}],
                        ),
                        AIMessage(content="Deploying to staging."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_interactive = AgentRuntime(settings=Settings(), thread_id="hitl-ask-interactive", yolo_mode=False)
            rt_interactive.graph = _make_runtime_graph(
                rt_interactive,
                model_interactive,
                backend=backend,
                checkpointer=MemorySaver(),
                tools=[ask_user],
                include_ask_user=True,
            )

            events = [e async for e in rt_interactive.run_streamed("Deploy app")]
            groups = parse_interrupts(_find_interrupt_event(events))
            action = groups[0].actions[0]
            assert action.name == "ask_user"
            assert action.allowed_decisions == ("respond",)

            resume_map = build_resume_payload(groups, [[build_decision(action, "respond", response_text="staging")]])
            resumed = [e async for e in rt_interactive.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Deploying to staging." in e["content"] for e in resumed)
            raw_int_msgs = await rt_interactive.get_thread_messages("hitl-ask-interactive")
            msgs_int = [m for m in raw_int_msgs if isinstance(m, ToolMessage)]
            assert len(msgs_int) == 1
            assert msgs_int[0].status == "success"
            assert msgs_int[0].content == "staging"

            # 2. Interactive + yolo_mode=True -> does NOT pause; returns autonomous fallback message
            model_yolo = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "ask_user", "args": {"question": "Which env?"}, "id": "ask-2"}],
                        ),
                        AIMessage(content="Used default env."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_yolo = AgentRuntime(settings=Settings(), thread_id="hitl-ask-yolo", yolo_mode=True)
            rt_yolo.graph = _make_runtime_graph(
                rt_yolo,
                model_yolo,
                backend=backend,
                checkpointer=MemorySaver(),
                tools=[ask_user],
                include_ask_user=True,
            )
            yolo_events = [e async for e in rt_yolo.run_streamed("Deploy app")]
            assert not any(e["type"] == "interrupt" for e in yolo_events)
            msgs_yolo = [m for m in await rt_yolo.get_thread_messages("hitl-ask-yolo") if isinstance(m, ToolMessage)]
            assert len(msgs_yolo) == 1
            assert "Autonomous mode (YOLO) is active" in str(msgs_yolo[0].content)

        # 3. Non-interactive runtime omits ask_user from tools, interrupt_on, and system_prompt
        for rt_disabled in (
            AgentRuntime(settings=Settings(), interactive=False),
            AgentRuntime(settings=Settings(hitl=HITLSettings(tools={"ask_user": False})), interactive=True),
        ):
            with (
                patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS),
                patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
                patch(
                    "ollama_agent.agent.agent.create_ollama_chat_model",
                    AsyncMock(return_value=MagicMock(num_ctx=8192)),
                ),
                patch("ollama_agent.agent.agent.create_summarization_tool_middleware", return_value=MagicMock()),
                patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
                patch("ollama_agent.agent.agent.create_deep_agent") as mock_cda,
                patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
            ):
                await rt_disabled._build_graph()
                kwargs = mock_cda.call_args.kwargs
                assert ask_user not in kwargs["tools"]
                assert "ask_user" not in kwargs["interrupt_on"]
                assert "# CLARIFYING QUESTIONS" not in kwargs["system_prompt"]
            await rt_disabled.aclose()

    async def test_write_to_read_only_and_dotfile_paths_denied_without_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            sys_skills_dir = root / "system_skills"
            project_dir = root / "project"
            for d in (agent_dir, sys_skills_dir, project_dir):
                d.mkdir()
            agents_md = agent_dir / "AGENTS.md"
            agents_md.write_text("immutable rules", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={
                    "/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True),
                    "/system_skills/": FilesystemBackend(root_dir=sys_skills_dir, virtual_mode=True),
                    "/project/": FilesystemBackend(root_dir=project_dir, virtual_mode=True),
                },
            )
            read_only_paths = ["/system_skills/**", "/agent/AGENTS.md", "/project/**"]
            permissions = [
                FilesystemPermission(
                    operations=["write"],
                    paths=expand_read_only_patterns(read_only_paths),
                    mode="deny",
                )
            ]
            model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/agent/AGENTS.md", "content": "overwritten"},
                                    "id": "tc-ro-1",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/system_skills/.pwned", "content": "bad"},
                                    "id": "tc-ro-2",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/project/.env", "content": "SECRET=1"},
                                    "id": "tc-ro-3",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/project/.git/config", "content": "bad"},
                                    "id": "tc-ro-4",
                                },
                            ],
                        ),
                        AIMessage(content="Cannot modify read-only files."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-ro-deny")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=backend,
                checkpointer=MemorySaver(),
                permissions=permissions,
            )

            events = [e async for e in runtime.run_streamed("Edit protected files")]
            assert not any(e["type"] == "interrupt" for e in events)
            assert agents_md.read_text(encoding="utf-8") == "immutable rules"
            assert not (sys_skills_dir / ".pwned").exists()
            assert not (project_dir / ".env").exists()
            assert not (project_dir / ".git" / "config").exists()
            tool_msgs = [m for m in await runtime.get_thread_messages("hitl-ro-deny") if isinstance(m, ToolMessage)]
            assert len(tool_msgs) == 4
            for msg in tool_msgs:
                assert "denied" in str(msg.content).lower() or "permission" in str(msg.content).lower()

    @staticmethod
    def _make_inspector_subagent(
        runtime: AgentRuntime,
        model: _FakeToolChatModel,
        *,
        permissions: list[FilesystemPermission],
        backend: CompositeBackend,
        hitl: HITLSettings,
    ) -> dict[str, Any]:
        fs_cfgs = build_fs_interrupt_configs(hitl, ("/agent/",), backend)
        sub_interrupt = build_interrupt_config(
            [],
            lambda req: runtime._should_interrupt_tool(req, permissions, backend),
            fs_interrupt_configs=fs_cfgs,
            paused_tool_call_ids=runtime._paused_tool_call_ids,
        )
        return {
            "name": "inspector",
            "description": "Reads memory",
            "system_prompt": "Inspect /agent/MEMORY.md",
            "model": model,
            "interrupt_on": sub_interrupt,
        }

    async def test_fs_interrupt_read_paths_dynamic_yolo_auto_approve_subagent_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            (agent_dir / "MEMORY.md").write_text("secret preference", encoding="utf-8")
            (root / "normal.txt").write_text("public data", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )
            hitl = HITLSettings(interrupt_read_paths=["/agent/**"])
            permissions = [
                FilesystemPermission(
                    operations=["write"],
                    paths=expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"]),
                    mode="deny",
                )
            ]
            checkpointer = MemorySaver()
            runtime = AgentRuntime(settings=Settings(hitl=hitl), thread_id="hitl-fs-read")
            inspector_model = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "sub-read-1"}
                            ],
                        ),
                        AIMessage(content="inspector done"),
                    ]
                ),
                disable_streaming=True,
            )
            main_model = _FakeToolChatModel(
                messages=iter(
                    [
                        # Turn 1: reading /normal.txt should NOT interrupt
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "read_file", "args": {"file_path": "/normal.txt"}, "id": "tc-norm"}],
                        ),
                        AIMessage(content="Read normal."),
                        # Turn 2: reading /agent/MEMORY.md interrupts
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-1"}
                            ],
                        ),
                        AIMessage(content="Read memory 1."),
                        # Turn 3: yolo_mode=True dynamically skips interrupt WITHOUT graph reload
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-2"}
                            ],
                        ),
                        AIMessage(content="Read memory yolo."),
                        # Turn 4: auto_approved_tools ("read_file") skips interrupt
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-3"}
                            ],
                        ),
                        AIMessage(content="Read memory allowed."),
                        # Turn 5: subagent reading /agent/MEMORY.md interrupts with [inspector] badge
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {"description": "Inspect memory", "subagent_type": "inspector"},
                                    "id": "tc-sub-insp",
                                }
                            ],
                        ),
                        AIMessage(content="Inspector finished."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime.graph = _make_runtime_graph(
                runtime,
                main_model,
                backend=backend,
                checkpointer=checkpointer,
                permissions=permissions,
                active_routes=("/agent/",),
                subagents=[
                    self._make_inspector_subagent(
                        runtime, inspector_model, permissions=permissions, backend=backend, hitl=hitl
                    )
                ],
            )

            # Turn 1: /normal.txt -> no interrupt
            assert not any([e["type"] == "interrupt" async for e in runtime.run_streamed("Read normal")])

            # Turn 2: /agent/MEMORY.md -> interrupts and resumes on approve
            ev_mem = [e async for e in runtime.run_streamed("Read memory")]
            groups = parse_interrupts(_find_interrupt_event(ev_mem))
            assert groups[0].actions[0].name == "read_file"
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "approve")]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Read memory 1." in e["content"] for e in resumed)

            # Turn 3: toggle yolo_mode=True dynamically without graph reload -> no interrupt
            runtime.yolo_mode = True
            assert not any([e["type"] == "interrupt" async for e in runtime.run_streamed("Read memory yolo")])

            # Turn 4: yolo off, allow read_file for session -> no interrupt
            runtime.yolo_mode = False
            runtime.auto_approved_tools.add("read_file")
            assert not any([e["type"] == "interrupt" async for e in runtime.run_streamed("Read memory allowed")])

            # Turn 5: clear session approvals -> subagent interrupts with [inspector] badge
            runtime.auto_approved_tools.clear()
            ev_sub = [e async for e in runtime.run_streamed("Delegate inspector")]
            sub_groups = parse_interrupts(_find_interrupt_event(ev_sub))
            assert sub_groups[0].actions[0].name == "read_file"
            assert sub_groups[0].actions[0].agent_name == "inspector"

            # Fresh runtime resumes the paused subagent read + turns YOLO on + rejects deterministically!
            rt2 = AgentRuntime(settings=Settings(hitl=hitl), thread_id="hitl-fs-read")
            rt2_sub = self._make_inspector_subagent(
                rt2,
                _FakeToolChatModel(messages=iter([AIMessage(content="Rejected sub read.")]), disable_streaming=True),
                permissions=permissions,
                backend=backend,
                hitl=hitl,
            )
            rt2.graph = _make_runtime_graph(
                rt2,
                _FakeToolChatModel(messages=iter([AIMessage(content="After reject.")]), disable_streaming=True),
                backend=backend,
                checkpointer=checkpointer,
                permissions=permissions,
                active_routes=("/agent/",),
                subagents=[rt2_sub],
            )
            pending = await rt2.get_pending_interrupts("hitl-fs-read")
            assert len(pending) == 1
            assert "sub-read-1" in rt2._paused_tool_call_ids

            rt2.yolo_mode = True
            p_groups = parse_interrupts({"type": "interrupt", "interrupts": pending})
            reject_map = build_resume_payload(p_groups, [[build_decision(p_groups[0].actions[0], "reject")]])
            resumed_reject = [e async for e in rt2.run_streamed(Command(resume=reject_map))]
            assert any(e["type"] == "text_delta" and "After reject." in e["content"] for e in resumed_reject)
            all_msgs = await rt2.get_thread_messages("hitl-fs-read")
            task_tool_msgs = [m for m in all_msgs if isinstance(m, ToolMessage) and m.tool_call_id == "tc-sub-insp"]
            assert len(task_tool_msgs) == 1
            assert "Rejected sub read." in str(task_tool_msgs[0].content)
            assert "secret preference" not in str(task_tool_msgs[0].content)

    async def test_fs_interrupt_write_paths_with_write_file_false_and_read_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            memory_file = agent_dir / "MEMORY.md"
            memory_file.write_text("initial", encoding="utf-8")
            (root / "normal.txt").write_text("ok", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )

            # 1. hitl.tools={"write_file": False} + interrupt_write_paths=["/agent/**"]
            hitl_write = HITLSettings(tools={"write_file": False}, interrupt_write_paths=["/agent/**"])
            model_w = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/workspace.txt", "content": "auto"},
                                    "id": "w-ws",
                                }
                            ],
                        ),
                        AIMessage(content="Workspace written."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/agent/MEMORY.md", "content": "updated"},
                                    "id": "w-mem",
                                }
                            ],
                        ),
                        AIMessage(content="Memory rejected."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_w = AgentRuntime(settings=Settings(hitl=hitl_write), thread_id="hitl-fs-write")
            rt_w.graph = _make_runtime_graph(
                rt_w,
                model_w,
                backend=backend,
                checkpointer=MemorySaver(),
                active_routes=("/agent/",),
            )

            ev_ws = [e async for e in rt_w.run_streamed("Write workspace")]
            assert not any(e["type"] == "interrupt" for e in ev_ws)
            assert (root / "workspace.txt").read_text(encoding="utf-8") == "auto"

            ev_mem = [e async for e in rt_w.run_streamed("Write memory")]
            groups_w = parse_interrupts(_find_interrupt_event(ev_mem))
            assert groups_w[0].actions[0].name == "write_file"
            rej_map = build_resume_payload(groups_w, [[build_decision(groups_w[0].actions[0], "reject")]])
            _ = [e async for e in rt_w.run_streamed(Command(resume=rej_map))]
            assert memory_file.read_text(encoding="utf-8") == "initial"

            # 2. hitl.tools={"read_file": ["approve", "reject"]} + interrupt_read_paths=["/agent/**"]
            hitl_read = HITLSettings(tools={"read_file": ["approve", "reject"]}, interrupt_read_paths=["/agent/**"])
            model_r = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "read_file", "args": {"file_path": "/normal.txt"}, "id": "r-norm"}],
                        ),
                        AIMessage(content="Read normal."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "r-mem"}
                            ],
                        ),
                        AIMessage(content="Read memory."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_r = AgentRuntime(settings=Settings(hitl=hitl_read), thread_id="hitl-fs-read-compose")
            rt_r.graph = _make_runtime_graph(
                rt_r,
                model_r,
                backend=backend,
                checkpointer=MemorySaver(),
                active_routes=("/agent/",),
            )

            # /normal.txt does NOT interrupt
            ev_rn = [e async for e in rt_r.run_streamed("Read normal")]
            assert not any(e["type"] == "interrupt" for e in ev_rn)

            # /agent/MEMORY.md interrupts with composed allowed_decisions=("approve", "reject")
            ev_rm = [e async for e in rt_r.run_streamed("Read memory")]
            groups_r = parse_interrupts(_find_interrupt_event(ev_rm))
            assert groups_r[0].actions[0].name == "read_file"
            assert groups_r[0].actions[0].allowed_decisions == ("approve", "reject")

    async def test_get_pending_interrupts_seeds_paused_ids_for_resumed_yolo_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)
            checkpointer = MemorySaver()
            thread_id = "hitl-resume-seed"

            # First runtime pauses on write_file
            model_1 = _FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/resumed.txt", "content": "should not exist"},
                                    "id": "tc-seed-1",
                                }
                            ],
                        ),
                    ]
                ),
                disable_streaming=True,
            )
            rt1 = AgentRuntime(settings=Settings(), thread_id=thread_id)
            rt1.graph = _make_runtime_graph(rt1, model_1, backend=backend, checkpointer=checkpointer)
            events_1 = [e async for e in rt1.run_streamed("Write resumed file")]
            _find_interrupt_event(events_1)

            # Second fresh runtime resumes the thread from the shared checkpointer
            model_2 = _FakeToolChatModel(
                messages=iter([AIMessage(content="Rejected after resume.")]),
                disable_streaming=True,
            )
            rt2 = AgentRuntime(settings=Settings(), thread_id=thread_id)
            rt2.graph = _make_runtime_graph(rt2, model_2, backend=backend, checkpointer=checkpointer)
            assert rt2._paused_tool_call_ids == set()

            pending = await rt2.get_pending_interrupts(thread_id)
            assert len(pending) == 1
            assert "tc-seed-1" in rt2._paused_tool_call_ids

            # Even if YOLO is turned on before rejecting, the seeded ID guarantees deterministic rejection
            rt2.yolo_mode = True
            groups = parse_interrupts({"type": "interrupt", "interrupts": pending})
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "reject")]])
            resumed = [e async for e in rt2.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Rejected after resume." in e["content"] for e in resumed)
            assert not (root / "resumed.txt").exists()
