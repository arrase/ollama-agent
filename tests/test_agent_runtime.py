from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from collections.abc import AsyncIterator
from importlib import resources
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from conftest import FakeToolChatModel, patch_build_graph_deps
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from ollama_agent.agent.agent import AgentRuntime, _prepare_instructions
from ollama_agent.agent.builtin_tools import (
    ask_user,
    get_effective_context_window,
    is_stealth_mode,
    rag_search,
    set_rag_manager,
)
from ollama_agent.agent.hitl import DEFAULT_ALLOWED_DECISIONS
from ollama_agent.agent.middleware import LiveMemoryMiddleware, RAGMiddleware, stream_tool_events_mw
from ollama_agent.core import ModelCapabilityError, ModelContextWindowError, OllamaChatModel, PromptProcessingError
from ollama_agent.mcp.loader import MCPConfigError
from ollama_agent.settings.config import (
    ModelSettings,
    RuntimeSettings,
    Settings,
    SubAgentMCPServer,
    SubAgentSettings,
)

_DEFAULT_INSTRUCTIONS = (
    resources.files("ollama_agent.settings")
    .joinpath("prompts/default_instructions.md")
    .read_text(encoding="utf-8")
    .strip()
)


class TestAgentRuntime(unittest.IsolatedAsyncioTestCase):
    """Unit and integration tests for AgentRuntime lifecycle, streaming, and settings updates."""

    def setUp(self) -> None:
        set_rag_manager(None)

    def tearDown(self) -> None:
        set_rag_manager(None)

    async def test_agent_runtime_lifecycle(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        with patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())) as mock_bg:
            await runtime.reload()
            assert runtime.graph is not None
            mock_bg.assert_awaited_once()

        with (
            patch("ollama_agent.agent.agent.save_settings") as mock_save,
            patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
        ):
            await runtime.set_model("qwen3:32b")
            assert runtime.settings.model.name == "qwen3:32b"

            await runtime.set_reasoning_effort("high")
            assert runtime.settings.model.reasoning_effort == "high"

            await runtime.set_context_window(16384)
            assert runtime.settings.model.context_window == 16384

            await runtime.set_context_window("max")
            ctx_window: int | str = runtime.settings.model.context_window
            assert ctx_window == "max"

            await runtime.set_model_param("temperature", 0.4)
            assert runtime.settings.model.temperature == 0.4
            assert mock_save.call_count == 5

            mock_save.reset_mock()
            with pytest.raises(ValueError):
                await runtime.set_reasoning_effort("")
            with pytest.raises(ModelContextWindowError):
                await runtime.set_context_window(0)
            with pytest.raises(ModelContextWindowError):
                await runtime.set_context_window("invalid")
            with pytest.raises(ValueError):
                await runtime.set_model_param("unknown_param", 1.0)
            with pytest.raises(ValueError):
                await runtime.set_model_param("temperature", 99.0)
            with pytest.raises(ValueError):
                await runtime.set_model_param("top_k", 1.5)
            with pytest.raises(ValueError):
                await runtime.set_model_param("temperature", value=True)
            mock_save.assert_not_called()

        await runtime.aclose()

    async def test_atomic_settings_rollback_on_build_failure(self) -> None:
        settings = Settings(
            model=ModelSettings(name="original:8b", reasoning_effort="default", context_window=8192, temperature=0.7)
        )
        runtime = AgentRuntime(settings=settings)

        with (
            patch("ollama_agent.agent.agent.save_settings") as mock_save,
            patch.object(AgentRuntime, "_build_graph", AsyncMock(side_effect=ModelCapabilityError("no tools support"))),
        ):
            with pytest.raises(ModelCapabilityError, match="no tools support"):
                await runtime.set_model("bad-model:latest")
            assert runtime.settings.model.name == "original:8b"

            with pytest.raises(ModelCapabilityError):
                await runtime.set_reasoning_effort("high")
            assert runtime.settings.model.reasoning_effort == "default"

            with pytest.raises(ModelCapabilityError):
                await runtime.set_context_window(32768)
            assert runtime.settings.model.context_window == 8192

            with pytest.raises(ModelCapabilityError):
                await runtime.set_model_param("temperature", 0.2)
            assert runtime.settings.model.temperature == 0.7

            mock_save.assert_not_called()

    async def test_persisted_settings_isolates_cli_overrides(self) -> None:
        persisted = Settings(
            model=ModelSettings(name="disk:8b", reasoning_effort="default", context_window=8192),
            runtime=RuntimeSettings(allow_traversal=False, builtin_tool_timeout=30),
        )
        effective = Settings(
            model=ModelSettings(name="disk:8b", reasoning_effort="low", context_window=16384),
            runtime=RuntimeSettings(allow_traversal=True, builtin_tool_timeout=120),
        )
        runtime = AgentRuntime(settings=effective, persisted_settings=persisted)

        with (
            patch("ollama_agent.agent.agent.save_settings") as mock_save,
            patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
        ):
            await runtime.set_model("qwen3:32b")

        assert runtime.settings.model.name == "qwen3:32b"
        assert runtime.settings.runtime.allow_traversal is True
        assert runtime.settings.model.reasoning_effort == "low"
        mock_save.assert_called_once_with(persisted)
        assert persisted.model.name == "qwen3:32b"
        assert persisted.runtime.allow_traversal is False
        assert persisted.runtime.builtin_tool_timeout == 30
        assert persisted.model.reasoning_effort == "default"
        assert persisted.model.context_window == 8192

    async def test_agent_runtime_rag_active_instructions_and_tools(self) -> None:
        settings = Settings()
        settings.rag.default_top_k = 8
        runtime = AgentRuntime(settings=settings)

        mock_mgr = MagicMock()
        mock_mgr.current_database = "active_docs"
        set_rag_manager(mock_mgr)

        with patch_build_graph_deps(instructions=_DEFAULT_INSTRUCTIONS) as deps:
            await runtime._build_graph()
            kwargs = deps.create_deep_agent.call_args.kwargs
            # Base system_prompt must not bake in stale RAG DB state; RAGMiddleware injects live context per turn.
            assert "# RAG POLICY" not in kwargs["system_prompt"]
            assert "active_docs" not in kwargs["system_prompt"]
            assert "operate on a virtual root" in kwargs["system_prompt"]
            assert rag_search in kwargs["tools"]
            rag_mws = [m for m in kwargs["middleware"] if isinstance(m, RAGMiddleware)]
            assert len(rag_mws) == 1
            assert rag_mws[0].default_top_k == 8
            gp_spec = next(sa for sa in kwargs["subagents"] if sa["name"] == "general-purpose")
            assert any(isinstance(m, RAGMiddleware) for m in gp_spec["middleware"])
            assert kwargs["skills"] == (("/system_skills/", "Built-in"), ("/skills/", "User"))

        mock_mgr.current_database = None
        with patch_build_graph_deps(instructions=_DEFAULT_INSTRUCTIONS) as deps:
            await runtime._build_graph()
            kwargs = deps.create_deep_agent.call_args.kwargs
            assert "# RAG POLICY" not in kwargs["system_prompt"]
            assert "active_docs" not in kwargs["system_prompt"]
            assert rag_search in kwargs["tools"]
            assert any(isinstance(m, RAGMiddleware) for m in kwargs["middleware"])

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

    def test_prepare_instructions_rag_active_does_not_bake_static_rag_policy(self) -> None:
        settings = Settings()
        mock_mgr = MagicMock()
        mock_mgr.current_database = "knowledge_base"
        set_rag_manager(mock_mgr)
        with patch("ollama_agent.agent.agent.load_instructions", return_value=_DEFAULT_INSTRUCTIONS):
            instructions = _prepare_instructions(settings)
        assert "# RAG POLICY" not in instructions
        assert "knowledge_base" not in instructions

        # Legacy v1 templates referencing rag_active/rag_database still render cleanly
        legacy_template = "{% if rag_active %}ACTIVE:{{ rag_database }}{% else %}INACTIVE{% endif %}"
        with patch("ollama_agent.agent.agent.load_instructions", return_value=legacy_template):
            rendered_legacy = _prepare_instructions(settings)
        assert "INACTIVE" in rendered_legacy

    async def test_agent_runtime_run_streamed_and_context_tokens(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(*_args: object, **_kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            yield (), "custom", {"type": "tool_call", "name": "test_tool"}
            ai_chunk = MagicMock(
                type="ai",
                content="Hello response",
                additional_kwargs={},
                response_metadata={"prompt_eval_count": 1200, "eval_count": 345},
            )
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
        runtime.graph = mock_graph

        events = [event async for event in runtime.run_streamed("Hello agent")]

        assert events == [
            {"type": "tool_call", "name": "test_tool"},
            {"type": "text_delta", "content": "Hello response"},
        ]
        assert runtime.last_context_tokens == 1545

    async def test_agent_runtime_run_streamed_multimodal_attachments(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        captured_inputs: list[Any] = []

        async def mock_astream(
            inputs: object, *_args: object, **_kwargs: object
        ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            captured_inputs.append(inputs)
            ai_chunk = MagicMock(type="ai", content="Described image", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        runtime.graph = mock_graph

        image_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        with patch(
            "ollama_agent.agent.agent.process_prompt_mentions",
            return_value=("Look at this image", [image_block], []),
        ):
            events = [e async for e in runtime.run_streamed("Look at @pic.png")]

        assert events == [{"type": "text_delta", "content": "Described image"}]
        assert len(captured_inputs) == 1
        assert captured_inputs[0]["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Look at this image"}, image_block],
            }
        ]

    async def test_agent_runtime_run_streamed_flushes_before_tool_call_and_filters_subagent_chunks(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        async def mock_astream(*_args: object, **kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            assert kwargs.get("subgraphs") is True
            c1 = MagicMock(type="ai", content="Before <th", additional_kwargs={}, response_metadata={})
            yield (), "messages", (c1, {"langgraph_node": "model"})
            yield (), "custom", {"type": "tool_call", "name": "task", "agent_name": "worker"}
            sub_chunk = MagicMock(
                type="ai",
                content="Subagent internal token",
                additional_kwargs={},
                response_metadata={"prompt_eval_count": 999, "eval_count": 1},
            )
            yield ("tools:sub-1",), "messages", (sub_chunk, {"langgraph_node": "model"})
            yield ("tools:sub-1",), "custom", {"type": "tool_call", "name": "read_file", "agent_name": "worker"}
            yield ("tools:sub-1",), "custom", {"type": "tool_output", "output_len": 42, "agent_name": "worker"}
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
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
        runtime.graph = mock_graph

        cmd: Command[Any] = Command(resume={"decisions": [{"type": "approve"}]})
        events = [event async for event in runtime.run_streamed(cmd)]

        assert events == [{"type": "text_delta", "content": "Resumed"}]

    async def test_agent_runtime_run_streamed_prompt_error(self) -> None:
        settings = Settings()
        runtime = AgentRuntime(settings=settings)
        runtime.graph = MagicMock()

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
        runtime.graph = MagicMock()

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
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))
        runtime.graph = mock_graph

        with tempfile.TemporaryDirectory() as tmpdir:
            outside_file = Path(tmpdir) / "secret.txt"
            outside_file.write_text("secret_data", encoding="utf-8")

            events = [event async for event in runtime.run_streamed(f"Analyze @{outside_file}")]

        assert events == [{"type": "text_delta", "content": "Done"}]

    async def test_count_effective_tokens_without_and_with_summary(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        mock_graph = MagicMock()
        runtime.graph = mock_graph

        long_msg = HumanMessage(content="Detailed historical context. " * 100)
        recent_msg = AIMessage(content="Recent concise answer.")
        summary_msg = HumanMessage(content="Short summary.")

        mock_graph.aget_state = AsyncMock(return_value=MagicMock(values={"messages": [long_msg, recent_msg]}))
        count_raw = await runtime.count_effective_tokens("thread-1")
        assert count_raw == count_tokens_approximately([long_msg, recent_msg])

        mock_graph.aget_state = AsyncMock(
            return_value=MagicMock(
                values={
                    "messages": [long_msg, recent_msg],
                    "_summarization_event": {
                        "cutoff_index": 1,
                        "summary_message": summary_msg,
                    },
                }
            )
        )
        count_summarized = await runtime.count_effective_tokens("thread-1")
        assert count_summarized == count_tokens_approximately([summary_msg, recent_msg])
        assert count_summarized < count_raw

        # Out-of-bounds cutoff_index must be ignored rather than corrupting the count
        mock_graph.aget_state = AsyncMock(
            return_value=MagicMock(
                values={
                    "messages": [long_msg, recent_msg],
                    "_summarization_event": {
                        "cutoff_index": 99,
                        "summary_message": summary_msg,
                    },
                }
            )
        )
        assert await runtime.count_effective_tokens("thread-1") == count_raw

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

    async def test_sqlite_checkpointer_closes_saver_when_setup_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "history.db"
            runtime = AgentRuntime(settings=Settings())

            fake_cp = MagicMock()
            fake_cp.setup = AsyncMock(side_effect=RuntimeError("corrupt schema"))
            fake_cm = MagicMock()
            fake_cm.__aenter__ = AsyncMock(return_value=fake_cp)
            fake_cm.__aexit__ = AsyncMock(return_value=None)

            with (
                patch("ollama_agent.agent.agent.HISTORY_DB_PATH", db_path),
                patch("ollama_agent.agent.agent.AsyncSqliteSaver.from_conn_string", return_value=fake_cm),
                pytest.raises(RuntimeError, match="corrupt schema"),
            ):
                await runtime._sqlite_checkpointer()

            fake_cm.__aexit__.assert_awaited_once()
            assert runtime._checkpointer is None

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
                cp2 = await runtime._sqlite_checkpointer()
                assert cp2 is not None
                assert cp1 is not cp2
                await runtime.aclose()

    async def test_build_graph_mcp_tools_subagents_and_show_info_reuse(self) -> None:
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
        shared_show_info = MagicMock(name="show_info")
        main_model = MagicMock(num_ctx=8192, effective_params={}, show_info=shared_show_info)

        with (
            patch_build_graph_deps(model=main_model, mcp_tools=[mock_main_mcp_tool]) as deps,
            patch(
                "ollama_agent.agent.subagents.build_model_from_settings",
                AsyncMock(return_value=MagicMock(num_ctx=8192)),
            ) as mock_sub_model,
            patch(
                "ollama_agent.agent.subagents.load_subagent_mcp_tools",
                AsyncMock(return_value=[mock_sub_mcp_tool]),
            ),
        ):
            await runtime._build_graph()

            # Main model show_info is forwarded to subagent sharing main model
            mock_sub_model.assert_awaited_once()
            assert mock_sub_model.call_args.kwargs["show_info"] is shared_show_info

            kwargs = deps.create_deep_agent.call_args.kwargs
            interrupt_on = kwargs["interrupt_on"]

            expected_main = {"main_fetch", "execute", "write_file", "edit_file", "delete", "ask_user"}
            assert expected_main <= set(interrupt_on)
            assert interrupt_on["main_fetch"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["delete"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["ask_user"]["allowed_decisions"] == ["respond"]
            assert ask_user in kwargs["tools"]

            subagents = kwargs["subagents"]
            assert len(subagents) == 2
            sub_spec = subagents[0]
            assert sub_spec["middleware"][0] is stream_tool_events_mw
            assert [type(m) for m in sub_spec["middleware"][1:]] == [LiveMemoryMiddleware]
            assert rag_search not in sub_spec["tools"]
            sub_interrupt_on = sub_spec["interrupt_on"]
            expected_sub = {"git_diff", "execute", "write_file", "edit_file", "delete", "ask_user"}
            assert expected_sub <= set(sub_interrupt_on)
            assert sub_interrupt_on["git_diff"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)

            gp_spec = subagents[1]
            assert gp_spec["name"] == "general-purpose"
            assert gp_spec["middleware"][0] is stream_tool_events_mw
            assert [type(m) for m in gp_spec["middleware"][1:]] == [RAGMiddleware, LiveMemoryMiddleware]
            assert "tools" not in gp_spec
            assert "interrupt_on" not in gp_spec

            req_main = MagicMock(tool_call={"name": "main_fetch"})
            req_sub = MagicMock(tool_call={"name": "git_diff"})
            assert interrupt_on["main_fetch"]["when"](req_main)
            assert sub_interrupt_on["git_diff"]["when"](req_sub)

            runtime.yolo_mode = True
            assert not interrupt_on["main_fetch"]["when"](req_main)
            assert not sub_interrupt_on["git_diff"]["when"](req_sub)

            runtime.yolo_mode = False
            runtime.auto_approved_tools.update({"main_fetch", "git_diff"})
            assert not interrupt_on["main_fetch"]["when"](req_main)
            assert not sub_interrupt_on["git_diff"]["when"](req_sub)

        await runtime.aclose()

    async def test_build_graph_taskgroup_unwraps_underlying_exception(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        with (
            patch_build_graph_deps(),
            patch(
                "ollama_agent.agent.agent.build_model_from_settings",
                AsyncMock(side_effect=ModelCapabilityError("cannot reach ollama")),
            ),
            pytest.raises(ModelCapabilityError, match="cannot reach ollama"),
        ):
            await runtime._build_graph()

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
            model = FakeToolChatModel(messages=iter([AIMessage(content="Turn 1"), AIMessage(content="Turn 2")]))
            graph = create_deep_agent(
                model=model,
                backend=backend,
                skills=["/skills/"],
                checkpointer=MemorySaver(),
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="live-reload-thread")
            runtime.graph = graph
            config: Any = {"configurable": {"thread_id": runtime.thread_id}}

            _ = [e async for e in runtime.run_streamed("Turn 1 prompt")]
            state_t1 = await graph.aget_state(config)
            assert [s["name"] for s in state_t1.values["skills_metadata"]] == ["alpha"]

            (skills_dir / "beta").mkdir(parents=True)
            (skills_dir / "beta" / "SKILL.md").write_text(
                "---\nname: beta\ndescription: Beta skill\n---\n\nBeta instructions body.\n",
                encoding="utf-8",
            )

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

    async def test_run_streamed_handles_none_token_metadata(self) -> None:
        runtime = AgentRuntime(settings=Settings())

        async def mock_astream(*_args: object, **_kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            chunk_both_none = MagicMock(
                type="ai",
                content="Part 1",
                additional_kwargs={},
                response_metadata={"prompt_eval_count": None, "eval_count": None},
            )
            yield (), "messages", (chunk_both_none, {})
            chunk_eval_none = MagicMock(
                type="ai",
                content=" Part 2",
                additional_kwargs={},
                response_metadata={"prompt_eval_count": 42, "eval_count": None},
            )
            yield (), "messages", (chunk_eval_none, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        runtime.graph = mock_graph

        events = [event async for event in runtime.run_streamed("Hello")]
        assert events == [
            {"type": "text_delta", "content": "Part 1"},
            {"type": "text_delta", "content": " Part 2"},
        ]
        assert runtime.last_context_tokens == 42

    async def test_owned_models_closed_on_reload_and_aclose_resets_state(self) -> None:
        settings = Settings(subagents=[SubAgentSettings(name="worker", description="Worker", system_prompt="Work.")])
        runtime = AgentRuntime(settings=settings)

        main_m1 = MagicMock(spec=OllamaChatModel)
        main_m1.num_ctx = 8192
        main_m1.effective_params = {"temperature": (0.5, "user")}
        main_m1.show_info = None
        main_m1.aclose = AsyncMock()
        sub_m1 = MagicMock(spec=OllamaChatModel)
        sub_m1.aclose = AsyncMock()

        main_m2 = MagicMock(spec=OllamaChatModel)
        main_m2.num_ctx = 16384
        main_m2.effective_params = {}
        main_m2.show_info = None
        main_m2.aclose = AsyncMock()
        sub_m2 = MagicMock(spec=OllamaChatModel)
        sub_m2.aclose = AsyncMock()

        with (
            patch_build_graph_deps(model=main_m1),
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=sub_m1)),
        ):
            await runtime.reload()

        assert runtime.model is main_m1
        assert runtime._owned_models == [main_m1, sub_m1]
        main_m1.aclose.assert_not_awaited()
        sub_m1.aclose.assert_not_awaited()

        with (
            patch_build_graph_deps(model=main_m2),
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=sub_m2)),
        ):
            await runtime.reload()

        main_m1.aclose.assert_awaited_once()
        sub_m1.aclose.assert_awaited_once()
        assert runtime._owned_models == [main_m2, sub_m2]
        main_m2.aclose.assert_not_awaited()
        sub_m2.aclose.assert_not_awaited()

        runtime._paused_tool_call_ids.add("tc-1")
        runtime.last_context_tokens = 123
        await runtime.aclose()

        main_m2.aclose.assert_awaited_once()
        sub_m2.aclose.assert_awaited_once()
        assert runtime._owned_models == []
        assert runtime.model is None
        assert runtime.graph is None
        assert runtime._paused_tool_call_ids == set()
        assert runtime.last_context_tokens == 0
        assert runtime.effective_context_window == 0
        assert runtime.effective_model_params == {}

    async def test_persisted_settings_rolls_back_when_save_fails(self) -> None:
        persisted = Settings(model=ModelSettings(name="disk:8b"))
        effective = Settings(model=ModelSettings(name="disk:8b"))
        runtime = AgentRuntime(settings=effective, persisted_settings=persisted)

        with (
            patch("ollama_agent.agent.agent.save_settings", side_effect=OSError("disk full")) as mock_save,
            patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
            pytest.raises(OSError, match="disk full"),
        ):
            await runtime.set_model("new-model:8b")

        mock_save.assert_called_once_with(persisted)
        assert persisted.model.name == "disk:8b"
        assert runtime.settings.model.name == "new-model:8b"

    async def test_incompatible_main_model_cancels_mcp_and_skips_subagents(self) -> None:
        settings = Settings(subagents=[SubAgentSettings(name="worker", description="Worker", system_prompt="Work.")])
        runtime = AgentRuntime(settings=settings)
        built_model = MagicMock(spec=OllamaChatModel)
        built_model.show_info = MagicMock()
        built_model.aclose = AsyncMock()
        mcp_cancelled = False

        async def slow_mcp() -> list[Any]:
            nonlocal mcp_cancelled
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                mcp_cancelled = True
                raise
            return []

        with (
            patch_build_graph_deps(model=built_model) as deps,
            patch("ollama_agent.agent.agent.load_main_mcp_tools", side_effect=slow_mcp),
            patch("ollama_agent.agent.agent.build_subagents", AsyncMock()) as mock_build_sub,
        ):
            deps.ensure_tools.side_effect = ModelCapabilityError("no tools")
            with pytest.raises(ModelCapabilityError, match="no tools"):
                await runtime._build_graph()

        assert mcp_cancelled is True
        mock_build_sub.assert_not_awaited()
        built_model.aclose.assert_awaited_once()

    async def test_build_graph_cancellation_closes_completed_model(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        built_model = MagicMock(spec=OllamaChatModel)
        built_model.show_info = None
        built_model.aclose = AsyncMock()
        model_ready = asyncio.Event()
        mcp_waiting = asyncio.Event()

        async def mark_ready(*_args: object, **_kwargs: object) -> None:
            model_ready.set()

        async def hang_mcp() -> list[Any]:
            await model_ready.wait()
            mcp_waiting.set()
            await asyncio.get_running_loop().create_future()
            return []

        with (
            patch_build_graph_deps(model=built_model) as deps,
            patch("ollama_agent.agent.agent.load_main_mcp_tools", side_effect=hang_mcp),
        ):
            deps.ensure_tools.side_effect = mark_ready
            task = asyncio.create_task(runtime._build_graph())
            await mcp_waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        built_model.aclose.assert_awaited_once()

    async def test_set_model_param_normalizes_alias_via_settings_validator(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        with (
            patch("ollama_agent.agent.agent.save_settings") as mock_save,
            patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
        ):
            await runtime.set_model_param("repetition_penalty", 1.2)

        assert runtime.settings.model.repeat_penalty == 1.2
        mock_save.assert_called_once()

    async def test_get_pending_interrupts_omits_subgraphs_flag(self) -> None:
        runtime = AgentRuntime(settings=Settings())
        mock_graph = MagicMock()
        mock_graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=(), tasks=()))
        runtime.graph = mock_graph

        interrupts = await runtime.get_pending_interrupts("thread-1")
        assert interrupts == ()
        mock_graph.aget_state.assert_awaited_once_with({"configurable": {"thread_id": "thread-1"}})

    async def test_reload_refresh_subagents_success_error_and_rollback(self) -> None:
        initial_sa = [SubAgentSettings(name="old", description="Old", system_prompt="Old.")]
        updated_sa = [SubAgentSettings(name="fresh", description="Fresh", system_prompt="Fresh.")]
        persisted = Settings(
            model=ModelSettings(name="disk:8b"),
            runtime=RuntimeSettings(allow_traversal=False),
            subagents=list(initial_sa),
        )
        effective = Settings(
            model=ModelSettings(name="override:32b"),
            runtime=RuntimeSettings(allow_traversal=True),
            subagents=list(initial_sa),
        )
        runtime = AgentRuntime(settings=effective, persisted_settings=persisted)

        # 1. Invalid YAML / OSError / ValueError translated to MCPConfigError
        for exc in (yaml.YAMLError("bad yaml"), ValueError("bad schema"), OSError("unreadable")):
            with (
                patch("ollama_agent.agent.agent.load_settings", side_effect=exc),
                pytest.raises(MCPConfigError),
            ):
                await runtime.reload(refresh_subagents=True)
            assert [s.name for s in runtime.settings.subagents] == ["old"]

        # 2. Rollback when _build_graph fails after loading fresh subagents
        disk_settings = Settings(
            model=ModelSettings(name="disk:8b"),
            runtime=RuntimeSettings(allow_traversal=False),
            subagents=list(updated_sa),
        )
        with (
            patch("ollama_agent.agent.agent.load_settings", return_value=disk_settings),
            patch.object(AgentRuntime, "_build_graph", AsyncMock(side_effect=MCPConfigError("bad sub mcp"))),
            pytest.raises(MCPConfigError, match="bad sub mcp"),
        ):
            await runtime.reload(refresh_subagents=True)
        assert [s.name for s in runtime.settings.subagents] == ["old"]
        assert [s.name for s in persisted.subagents] == ["old"]

        # 3. Success updates subagents, syncs persisted_settings copy, preserves CLI/session overrides
        with (
            patch("ollama_agent.agent.agent.load_settings", return_value=disk_settings),
            patch.object(AgentRuntime, "_build_graph", AsyncMock(return_value=MagicMock())),
        ):
            await runtime.reload(refresh_subagents=True)
        assert [s.name for s in runtime.settings.subagents] == ["fresh"]
        assert [s.name for s in persisted.subagents] == ["fresh"]
        assert persisted.subagents is not runtime.settings.subagents
        assert runtime.settings.model.name == "override:32b"
        assert runtime.settings.runtime.allow_traversal is True

    async def test_run_streamed_propagates_effective_context_window_and_stealth_mode(self) -> None:
        runtime = AgentRuntime(settings=Settings(), stealth_mode=True)
        runtime.effective_context_window = 24_576
        observed: list[tuple[int, bool]] = []

        async def mock_astream(*_args: object, **_kwargs: object) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            observed.append((get_effective_context_window(), is_stealth_mode()))
            ai_chunk = MagicMock(type="ai", content="Done", additional_kwargs={}, response_metadata={})
            yield (), "messages", (ai_chunk, {})

        mock_graph = MagicMock()
        mock_graph.astream = mock_astream
        runtime.graph = mock_graph

        events = [e async for e in runtime.run_streamed("Check ctx")]
        assert events == [{"type": "text_delta", "content": "Done"}]
        assert observed == [(24_576, True)]
        assert get_effective_context_window() == 24_576
        assert is_stealth_mode() is True

        runtime.stealth_mode = False
        _ = [e async for e in runtime.run_streamed("Check non-stealth")]
        assert observed == [(24_576, True), (24_576, False)]
        assert is_stealth_mode() is False
