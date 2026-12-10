from __future__ import annotations

import asyncio
import io
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from conftest import make_repl_environment, recording_console
from rich.console import Console

from ollama_agent.agent.agent import AgentRuntime
from ollama_agent.agent.episodic_memory import HistoryError
from ollama_agent.core.models import ModelCapabilityError, ModelContextWindowError
from ollama_agent.interfaces.commands.agents import list_subagents as list_subagents_mod
from ollama_agent.interfaces.commands.dispatch import REPLHandler, build_repl_handlers, safe_call
from ollama_agent.interfaces.commands.models import (
    ensure_model_configured,
    list_models,
    set_model,
)
from ollama_agent.interfaces.commands.params import (
    set_context_window,
    set_effort,
    set_model_param,
    show_context_window,
    show_effort,
    show_model_params,
)
from ollama_agent.interfaces.commands.registry import (
    CMD_AGENTS,
    CMD_CONTEXT,
    CMD_EFFORT,
    CMD_MCP,
    CMD_MODEL,
    CMD_PARAMS,
    CMD_RAG,
    CMD_SESSION,
    CMD_SKILL,
    CMD_TASK,
)
from ollama_agent.mcp import MCPConfigError
from ollama_agent.rag import RAGError
from ollama_agent.settings.config import Settings
from ollama_agent.skills import SkillError
from ollama_agent.tasks.commands import TaskError


def _repl_handlers(**overrides: object) -> dict[str, REPLHandler]:
    """Registry built from a fully-stubbed REPLEnvironment."""
    return build_repl_handlers(make_repl_environment(**overrides))


class TestInterfacesCommands(unittest.IsolatedAsyncioTestCase):
    """Unit tests for REPL dispatch, model, parameter, and subagent commands."""

    def test_list_subagents_path_escaping(self) -> None:
        console = recording_console()
        with patch("ollama_agent.interfaces.commands.agents.SETTINGS_PATH", Path("/opt/[proj]/settings.yaml")):
            list_subagents_mod(console, Settings())
        out = console.export_text()
        assert "/opt/[proj]/settings.yaml" in out

    async def test_safe_call_sync_and_async_returns_value(self) -> None:
        console = recording_console()

        def sync_fn(x: int) -> int:
            return x * 2

        async def async_fn(x: int) -> str:
            return f"ok:{x}"

        sync_result = await safe_call(sync_fn, 21, console=console)
        async_result = await safe_call(async_fn, 7, console=console)
        assert sync_result == 42
        assert async_result == "ok:7"

    async def test_safe_call_reports_domain_and_unexpected_errors_and_returns_none(self) -> None:
        for exc in (
            SkillError("Skill failed"),
            TaskError("Task failed [/x]"),
            RAGError("RAG failed"),
            HistoryError("History DB broken"),
            MCPConfigError("MCP config invalid"),
            ModelCapabilityError("No tools"),
            ModelContextWindowError("Bad ctx"),
        ):
            with self.subTest(exc=type(exc).__name__):
                console = recording_console()

                def raiser(err: Exception = exc) -> str:
                    raise err

                result = await safe_call(raiser, console=console)
                assert result is None
                assert str(exc) in console.export_text()

        console = recording_console()

        def raise_unexpected() -> str:
            raise RuntimeError("unexpected boom")

        unexpected_result = await safe_call(raise_unexpected, console=console)
        assert unexpected_result is None
        assert "unexpected boom" in console.export_text()

    async def test_list_models_empty_populated_and_errors(self) -> None:
        console = recording_console()
        with patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[])):
            await list_models(console, current_model="gemma4:26b", base_url="http://localhost:11434")
            assert "No models found" in console.export_text()

        mock_m1 = MagicMock(model="gemma4:26b", size=1024**3 * 15)
        mock_m2 = MagicMock(model="llama3:8b", size=1024**3 * 5)
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m1, mock_m2])),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=True)),
        ):
            await list_models(console, current_model="gemma4:26b", base_url="http://localhost:11434")
            out = console.export_text()
            assert "gemma4:26b" in out
            assert "llama3:8b" in out
            assert "current" in out

        for err in (ConnectionError("Cannot connect"), httpx.TimeoutException("timed out")):
            with (
                self.subTest(err=type(err).__name__),
                patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(side_effect=err)),
            ):
                await list_models(console, current_model="gemma4:26b", base_url="http://localhost:11434")
                assert "Error listing models" in console.export_text()

    async def test_list_models_bounds_concurrent_show_probes(self) -> None:
        console = recording_console()
        models = [MagicMock(model=f"m{i}:7b", size=1024**3) for i in range(20)]
        in_flight = 0
        peak_in_flight = 0

        async def slow_probe(_model: str, _base_url: str) -> bool:
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return True

        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=models)),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", side_effect=slow_probe),
        ):
            await list_models(console, current_model="m0:7b", base_url="http://localhost:11434")

        assert 1 < peak_in_flight <= 8

    async def test_set_model_flows_latest_alias_and_errors(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        runtime.settings.model.name = "gemma4:26b"
        runtime.settings.model.base_url = "http://localhost:11434"
        runtime.set_model = AsyncMock()

        # Not found
        with patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[])):
            await set_model(console, "nonexistent_model", runtime=runtime)
            runtime.set_model.assert_not_awaited()
            assert "not found" in console.export_text()

        # Same model short-circuits BEFORE calling /api/tags
        with patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock()) as mock_tags:
            await set_model(console, "gemma4:26b", runtime=runtime)
            mock_tags.assert_not_awaited()
            runtime.set_model.assert_not_awaited()
            assert "Already using model" in console.export_text()

        # `:latest` alias no-op also short-circuits before /api/tags
        runtime.settings.model.name = "llama3:latest"
        with patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock()) as mock_tags:
            await set_model(console, "llama3", runtime=runtime)
            mock_tags.assert_not_awaited()
            assert "Already using model 'llama3:latest'" in console.export_text()

        # `:latest` alias resolves when switching to another model
        runtime.settings.model.name = "gemma4:26b"
        mock_m1 = MagicMock(model="gemma4:26b")
        mock_m2 = MagicMock(model="llama3:latest")
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m1, mock_m2])),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=True)),
        ):
            await set_model(console, "llama3", runtime=runtime)
            runtime.set_model.assert_awaited_once_with("llama3:latest")
            assert "Switched from gemma4:26b to llama3:latest" in console.export_text()

        # Timeout & capability/context errors during reload are caught and reported cleanly
        for err in (
            httpx.TimeoutException("read timeout"),
            ModelCapabilityError("no tools"),
            ModelContextWindowError("bad ctx"),
        ):
            with self.subTest(err=type(err).__name__):
                runtime.set_model = AsyncMock(side_effect=err)
                with (
                    patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m2])),
                    patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=True)),
                ):
                    await set_model(console, "llama3:latest", runtime=runtime)
                assert "Failed to switch to model" in console.export_text()

        # Timeout while checking /api/tags is caught and reported cleanly
        with patch(
            "ollama_agent.interfaces.commands.models._list_models",
            AsyncMock(side_effect=httpx.TimeoutException("connect timeout")),
        ):
            await set_model(console, "qwen3:32b", runtime=runtime)
            assert "Error checking model" in console.export_text()

    def test_show_and_set_effort(self) -> None:
        console = recording_console()
        runtime = AgentRuntime()
        runtime.settings.model.reasoning_effort = "default"
        runtime.settings.model.name = "llama3.2:3b"

        show_effort(console, runtime)
        out = console.export_text()
        assert "Current reasoning effort" in out
        assert "default" in out
        assert "llama3.2:3b" in out

        mock_rt = MagicMock()
        mock_rt.settings.model.reasoning_effort = "default"
        mock_rt.settings.model.name = "qwen3.8:27b"
        mock_rt.model.show_info = MagicMock(thinking={"values": ["low", "high", "max"], "default": "max"})

        show_effort(console, mock_rt)
        out2 = console.export_text()
        assert "Current reasoning effort: default (effective: max)" in out2
        assert "Model thinking controls: ['low', 'high', 'max'] (default: max)" in out2

        # Bracketed model names must render literally without Rich markup parsing errors.
        mock_rt.settings.model.name = "custom[/bold]:latest"
        show_effort(console, mock_rt)
        assert "custom[/bold]:latest" in console.export_text()

    async def test_set_effort_cases_and_errors(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        runtime.model.show_info = MagicMock(thinking={"values": ["low", "medium", "high"], "default": "medium"})
        runtime.settings.model.reasoning_effort = "medium"
        runtime.settings.model.name = "qwen3.8:27b"
        runtime.set_reasoning_effort = AsyncMock()

        await set_effort(console, "   ", runtime=runtime)
        assert "cannot be empty" in console.export_text()

        await set_effort(console, "super_extreme", runtime=runtime)
        assert "Invalid reasoning effort" in console.export_text()

        await set_effort(console, "medium", runtime=runtime)
        assert "Already using reasoning effort" in console.export_text()
        runtime.set_reasoning_effort.assert_not_awaited()

        await set_effort(console, "high", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("high")
        assert "Switched reasoning effort" in console.export_text()

        # Default and boolean aliases
        runtime.settings.model.reasoning_effort = "high"
        runtime.set_reasoning_effort.reset_mock()
        await set_effort(console, "default", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("default")

        runtime.model.show_info = MagicMock(thinking={"values": [False, True], "default": True})
        runtime.settings.model.reasoning_effort = "true"
        runtime.set_reasoning_effort.reset_mock()
        await set_effort(console, "disabled", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("false")

        # Thinking-only model rejects disabled, maps enabled -> default
        runtime.model.show_info = MagicMock(thinking={"values": ["low", "high", "max"], "default": "max"})
        runtime.settings.model.reasoning_effort = "low"
        runtime.set_reasoning_effort.reset_mock()
        await set_effort(console, "enabled", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("max")
        runtime.set_reasoning_effort.reset_mock()
        await set_effort(console, "disabled", runtime=runtime)
        assert "thinking-only model" in console.export_text()
        runtime.set_reasoning_effort.assert_not_called()

        # values=None and missing default key
        runtime.model.show_info = MagicMock(thinking={"values": None, "default": "low"})
        runtime.settings.model.reasoning_effort = "high"
        await set_effort(console, "low", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("low")

        runtime.model.show_info = MagicMock(thinking={"values": ["low", "high"]})
        runtime.settings.model.reasoning_effort = "high"
        runtime.set_reasoning_effort.reset_mock()
        await set_effort(console, "enabled", runtime=runtime)
        runtime.set_reasoning_effort.assert_awaited_once_with("low")

        # Timeout & capability errors are caught and reported cleanly
        for err in (httpx.TimeoutException("timeout"), ModelCapabilityError("failed")):
            with self.subTest(err=type(err).__name__):
                runtime.settings.model.reasoning_effort = "low"
                runtime.set_reasoning_effort = AsyncMock(side_effect=err)
                await set_effort(console, "high", runtime=runtime)
                assert "Failed to switch reasoning effort" in console.export_text()

    async def test_show_and_set_context_window(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        runtime.settings.model.context_window = "max"
        runtime.effective_context_window = 131072
        runtime.settings.model.name = "llama3.2:3b"

        show_context_window(console, runtime)
        out = console.export_text()
        assert "Current context window: max" in out
        assert "131072 tokens" in out

        # Bracketed model names render literally for both effective-differs and plain branches.
        runtime.settings.model.name = "custom[/bold]:latest"
        show_context_window(console, runtime)
        assert "custom[/bold]:latest" in console.export_text()
        runtime.effective_context_window = None
        show_context_window(console, runtime)
        assert "custom[/bold]:latest" in console.export_text()

        runtime.settings.model.context_window = 16384
        runtime.set_context_window = AsyncMock()

        await set_context_window(console, "invalid_val", runtime=runtime)
        assert "Invalid context_window" in console.export_text()
        await set_context_window(console, "0", runtime=runtime)
        assert "Invalid context_window" in console.export_text()
        await set_context_window(console, "16384", runtime=runtime)
        assert "Already using context window" in console.export_text()
        runtime.set_context_window.assert_not_awaited()

        runtime.settings.model.context_window = 10000
        runtime.effective_context_window = 16384
        await set_context_window(console, "16384", runtime=runtime)
        runtime.set_context_window.assert_awaited_once_with(16384)
        assert "Switched context window" in console.export_text()

        runtime.set_context_window.reset_mock()
        runtime.effective_context_window = 131072
        await set_context_window(console, "max", runtime=runtime)
        runtime.set_context_window.assert_awaited_once_with("max")

        for err in (httpx.TimeoutException("timeout"), ModelContextWindowError("unsupported")):
            with self.subTest(err=type(err).__name__):
                runtime.set_context_window = AsyncMock(side_effect=err)
                await set_context_window(console, "32768", runtime=runtime)
                assert "Failed to switch context window" in console.export_text()

    async def test_show_and_set_model_params(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        runtime.settings.model.name = "llama3.2:3b"
        runtime.effective_model_params = {
            "temperature": (0.7, "user"),
            "top_p": (0.85, "modelfile"),
        }

        show_model_params(console, runtime)
        out = console.export_text()
        assert "Active Model Parameters" in out
        assert "temperature" in out
        assert "User Config" in out
        assert "Modelfile" in out

        runtime.effective_model_params = {}
        show_model_params(console, runtime)
        assert "No active parameter data for model 'llama3.2:3b'." in console.export_text()

        runtime.set_model_param = AsyncMock()
        await set_model_param(console, "temperature", "0.5", runtime=runtime)
        runtime.set_model_param.assert_awaited_once_with("temperature", 0.5)
        out_set = console.export_text()
        assert "Set temperature to 0.5" in out_set

        # repetition_penalty alias maps to repeat_penalty
        runtime.set_model_param.reset_mock()
        await set_model_param(console, "repetition_penalty", "1.2", runtime=runtime)
        runtime.set_model_param.assert_awaited_once_with("repeat_penalty", 1.2)

        # Invalid name, type, and out-of-range values
        runtime.set_model_param.reset_mock()
        await set_model_param(console, "invalid_param", "0.5", runtime=runtime)
        assert "Unknown parameter" in console.export_text()
        await set_model_param(console, "temperature", "not_a_number", runtime=runtime)
        assert "Invalid value" in console.export_text()
        await set_model_param(console, "temperature", "99", runtime=runtime)
        assert "between" in console.export_text()
        await set_model_param(console, "top_k", "-1", runtime=runtime)
        assert "between" in console.export_text()
        runtime.set_model_param.assert_not_awaited()

        # Timeout & capability errors from runtime.set_model_param are caught cleanly
        for err in (httpx.TimeoutException("timeout"), ModelCapabilityError("reload failed")):
            with self.subTest(err=type(err).__name__):
                runtime.set_model_param = AsyncMock(side_effect=err)
                await set_model_param(console, "temperature", "0.7", runtime=runtime)
                assert str(err) in console.export_text()

    def test_build_repl_handlers_registry_uses_canonical_commands(self) -> None:
        handlers = build_repl_handlers(make_repl_environment())
        expected = {
            CMD_SESSION,
            CMD_MODEL,
            CMD_EFFORT,
            CMD_CONTEXT,
            CMD_PARAMS,
            CMD_TASK,
            CMD_SKILL,
            CMD_RAG,
            CMD_MCP,
            CMD_AGENTS,
        }
        assert set(handlers) == expected

    async def test_repl_dispatch_model_effort_context_and_params(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        runtime.settings.model.name = "gemma4:26b"
        runtime.settings.model.base_url = "http://localhost:11434"
        runtime.effective_model_params = {"temperature": (0.8, "user")}

        handlers = _repl_handlers(runtime=runtime, console=console)

        # Console.export_text() defaults to clear=True, so each assertion inspects only
        # the output produced since the previous export_text() call.
        handlers["/params"]([])
        out_params = console.export_text()
        assert "Active Model Parameters" in out_params
        assert "0.8" in out_params

        handlers["/params"](["list"])
        assert "Active Model Parameters" in console.export_text()

        handlers["/params"](["set", "temperature"])
        assert "Usage: /params set" in console.export_text()

        with patch("ollama_agent.interfaces.commands.dispatch.list_models", AsyncMock()) as mock_list_models:
            await safe_call(handlers["/model"], ["list"], console=console)
            mock_list_models.assert_awaited_once_with(console, "gemma4:26b", "http://localhost:11434")

        with patch("ollama_agent.interfaces.commands.dispatch.set_model", AsyncMock()) as mock_set_model:
            await safe_call(handlers["/model"], ["set", "llama3:8b"], console=console)
            mock_set_model.assert_awaited_once_with(console, "llama3:8b", runtime=runtime)
            mock_set_model.reset_mock()
            await safe_call(handlers["/model"], ["some-model"], console=console)
            mock_set_model.assert_awaited_once_with(console, "some-model", runtime=runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.show_effort") as mock_show_effort:
            handlers["/effort"]([])
            mock_show_effort.assert_called_once_with(console, runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.set_effort", AsyncMock()) as mock_set_effort:
            await safe_call(handlers["/effort"], ["set", "high"], console=console)
            mock_set_effort.assert_awaited_with(console, "high", runtime=runtime)
            await safe_call(handlers["/effort"], ["low"], console=console)
            mock_set_effort.assert_awaited_with(console, "low", runtime=runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.show_context_window") as mock_show_ctx:
            handlers["/context"]([])
            mock_show_ctx.assert_called_once_with(console, runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.set_context_window", AsyncMock()) as mock_set_ctx:
            await safe_call(handlers["/context"], ["set", "16384"], console=console)
            mock_set_ctx.assert_awaited_with(console, "16384", runtime=runtime)
            await safe_call(handlers["/context"], ["max"], console=console)
            mock_set_ctx.assert_awaited_with(console, "max", runtime=runtime)

    async def test_repl_dispatch_task_skill_session_mcp_and_agents(self) -> None:
        console = recording_console()
        task_ctx = MagicMock()
        skills_ctx = MagicMock()
        runtime = MagicMock()
        runtime.thread_id = "sess-cur"

        handlers = _repl_handlers(
            runtime=runtime,
            task_ctx=task_ctx,
            skills_ctx=skills_ctx,
            console=console,
        )

        with patch("ollama_agent.interfaces.commands.dispatch.list_tasks") as mock_list_tasks:
            handlers["/task"]([])
            mock_list_tasks.assert_called_once_with(task_ctx)

        with patch("ollama_agent.interfaces.commands.dispatch.delete_task") as mock_del_task:
            handlers["/task"](["delete", "my-task"])
            mock_del_task.assert_called_once_with(task_ctx, "my-task")

        with patch("ollama_agent.interfaces.commands.dispatch.list_skills") as mock_list_skills:
            handlers["/skill"]([])
            mock_list_skills.assert_called_once_with(skills_ctx)

        with patch("ollama_agent.interfaces.commands.dispatch.show_skill") as mock_show_skill:
            handlers["/skill"](["show", "my-skill"])
            mock_show_skill.assert_called_once_with(skills_ctx, "my-skill")

        with patch("ollama_agent.interfaces.commands.dispatch.delete_skill") as mock_del_skill:
            handlers["/skill"](["delete", "my-skill"])
            mock_del_skill.assert_called_once_with(skills_ctx, "my-skill")

        with patch("ollama_agent.interfaces.commands.dispatch.list_sessions") as mock_list_sess:
            handlers["/session"]([])
            mock_list_sess.assert_called_once_with(console, current_thread_id="sess-cur")

        with patch("ollama_agent.interfaces.commands.dispatch.search_sessions") as mock_search_sess:
            handlers["/session"](["search", "my", "query"])
            mock_search_sess.assert_called_once_with(console, "my query", current_thread_id="sess-cur")

        # /session delete returns the resolved deleted thread_id through safe_call.
        with patch(
            "ollama_agent.interfaces.commands.dispatch.delete_session",
            return_value="session-12345678",
        ) as mock_del_sess:
            deleted = await safe_call(handlers["/session"], ["delete", "session-1234"], console=console)
            assert deleted == "session-12345678"
            mock_del_sess.assert_called_once_with(console, "session-1234")

    async def test_repl_dispatch_mcp_and_agents(self) -> None:
        console = recording_console()
        runtime = MagicMock()
        handlers = _repl_handlers(runtime=runtime, console=console)

        with patch("ollama_agent.interfaces.commands.dispatch.list_mcp_servers", AsyncMock()) as mock_list_mcp:
            await safe_call(handlers["/mcp"], [], console=console)
            mock_list_mcp.assert_awaited_once_with(console, settings=runtime.settings)
            mock_list_mcp.reset_mock()
            await safe_call(handlers["/mcp"], ["status"], console=console)
            mock_list_mcp.assert_awaited_once_with(console, settings=runtime.settings)

        runtime.reload = AsyncMock()
        with patch("ollama_agent.interfaces.commands.dispatch.reload_mcp_servers", AsyncMock()) as mock_reload_mcp:
            await safe_call(handlers["/mcp"], ["reload"], console=console)
            mock_reload_mcp.assert_awaited_once()
            assert mock_reload_mcp.await_args is not None
            assert mock_reload_mcp.await_args.args[0] is console
            await mock_reload_mcp.await_args.args[1]()
            runtime.reload.assert_awaited_once_with(refresh_subagents=True)

        with patch(
            "ollama_agent.interfaces.commands.dispatch.reload_mcp_servers",
            AsyncMock(side_effect=MCPConfigError("Malformed mcp.json")),
        ):
            await safe_call(handlers["/mcp"], ["reload"], console=console)
            assert "Malformed mcp.json" in console.export_text()

        with patch("ollama_agent.interfaces.commands.dispatch.list_subagents") as mock_list_subagents:
            await safe_call(handlers["/agents"], [], console=console)
            mock_list_subagents.assert_called_once_with(console, settings=runtime.settings)
            mock_list_subagents.reset_mock()
            await safe_call(handlers["/agents"], ["list"], console=console)
            mock_list_subagents.assert_called_once_with(console, settings=runtime.settings)

    async def test_repl_dispatch_case_insensitive_subcommands_preserve_value_case(self) -> None:
        console = recording_console()
        task_ctx = MagicMock()
        skills_ctx = MagicMock()
        rag_ctx = MagicMock()
        runtime = MagicMock()
        runtime.thread_id = "sess-cur"
        runtime.settings.model.name = "gemma4:26b"
        runtime.settings.model.base_url = "http://localhost:11434"
        runtime.effective_model_params = {"temperature": (0.7, "user")}
        handlers = _repl_handlers(
            runtime=runtime,
            task_ctx=task_ctx,
            skills_ctx=skills_ctx,
            get_rag_ctx=lambda: rag_ctx,
            console=console,
        )

        with patch("ollama_agent.interfaces.commands.dispatch.list_models", AsyncMock()) as mock_list_models:
            await safe_call(handlers["/model"], ["LIST"], console=console)
            mock_list_models.assert_awaited_once_with(console, "gemma4:26b", "http://localhost:11434")

        with patch("ollama_agent.interfaces.commands.dispatch.set_model", AsyncMock()) as mock_set_model:
            await safe_call(handlers["/model"], ["SET", "MyModel:7B"], console=console)
            mock_set_model.assert_awaited_once_with(console, "MyModel:7B", runtime=runtime)
            mock_set_model.reset_mock()
            await safe_call(handlers["/model"], ["MyModel:7B"], console=console)
            mock_set_model.assert_awaited_once_with(console, "MyModel:7B", runtime=runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.show_effort") as mock_show_effort:
            handlers["/effort"](["LIST"])
            mock_show_effort.assert_called_once_with(console, runtime)

        with patch("ollama_agent.interfaces.commands.dispatch.show_context_window") as mock_show_ctx:
            handlers["/context"](["LIST"])
            mock_show_ctx.assert_called_once_with(console, runtime)

        handlers["/params"](["LIST"])
        assert "Active Model Parameters" in console.export_text()

        with patch("ollama_agent.interfaces.commands.dispatch.list_subagents") as mock_agents:
            handlers["/agents"](["LIST"])
            mock_agents.assert_called_once_with(console, settings=runtime.settings)

        with patch("ollama_agent.interfaces.commands.dispatch.list_mcp_servers", AsyncMock()) as mock_mcp:
            await safe_call(handlers["/mcp"], ["STATUS"], console=console)
            mock_mcp.assert_awaited_once_with(console, settings=runtime.settings)

        with patch("ollama_agent.interfaces.commands.dispatch.delete_task") as mock_del_task:
            handlers["/task"](["DELETE", "MyTask"])
            mock_del_task.assert_called_once_with(task_ctx, "MyTask")

        with patch("ollama_agent.interfaces.commands.dispatch.show_skill") as mock_show_skill:
            handlers["/skill"](["SHOW", "MySkill"])
            mock_show_skill.assert_called_once_with(skills_ctx, "MySkill")

        with patch("ollama_agent.interfaces.commands.dispatch.show_rag_status") as mock_rag_status:
            handlers["/rag"](["STATUS"])
            mock_rag_status.assert_called_once_with(rag_ctx)

        with patch("ollama_agent.interfaces.commands.dispatch.search_sessions") as mock_search_sess:
            handlers["/session"](["SEARCH", "CamelCase", "Query"])
            mock_search_sess.assert_called_once_with(console, "CamelCase Query", current_thread_id="sess-cur")

        # Unknown subcommands preserve original casing in error messages.
        handlers["/rag"](["BoGuS"])
        assert "'BoGuS'" in console.export_text()

    async def test_repl_rag_basic_and_conditional_reload(self) -> None:
        console = recording_console()
        rag_mgr = MagicMock(current_database=None)
        rag_mgr.aload_database = AsyncMock(side_effect=lambda name: setattr(rag_mgr, "current_database", name))
        rag_mgr.aunload = AsyncMock(side_effect=lambda: setattr(rag_mgr, "current_database", None))

        def _fake_delete(name: str) -> None:
            if rag_mgr.current_database == name:
                rag_mgr.current_database = None

        rag_mgr.adelete_database = AsyncMock(side_effect=_fake_delete)
        rag_ctx = MagicMock(rag_manager=rag_mgr, console=console)
        rag_ctx.aresolve_database = AsyncMock(side_effect=lambda name: name)
        runtime = MagicMock(reload=AsyncMock())
        handlers = _repl_handlers(runtime=runtime, get_rag_ctx=lambda: rag_ctx, console=console)

        with patch("ollama_agent.interfaces.commands.dispatch.show_rag_status") as mock_status:
            handlers["/rag"](["status"])
            mock_status.assert_called_once_with(rag_ctx)

        with patch("ollama_agent.interfaces.commands.dispatch.list_rag_databases", AsyncMock()) as mock_list:
            await safe_call(handlers["/rag"], ["list"], console=console)
            mock_list.assert_awaited_once_with(rag_ctx)

        with patch("ollama_agent.interfaces.commands.dispatch.create_rag_database", AsyncMock()) as mock_create:
            await safe_call(handlers["/rag"], ["create", "my-db"], console=console)
            mock_create.assert_awaited_once_with(rag_ctx, "my-db")

        # Unload with no active DB is a no-op -> no aunload, no reload.
        await safe_call(handlers["/rag"], ["unload"], console=console)
        rag_mgr.aunload.assert_not_awaited()
        runtime.reload.assert_not_awaited()
        assert "No RAG database is currently loaded." in console.export_text()

        # Load new DB reloads once and prints confirmation; loading already-active DB does not reload.
        await safe_call(handlers["/rag"], ["load", "db_a"], console=console)
        rag_mgr.aload_database.assert_awaited_once_with("db_a")
        runtime.reload.assert_awaited_once()
        assert "Loaded RAG database: db_a" in console.export_text()

        rag_mgr.aload_database.reset_mock()
        runtime.reload.reset_mock()
        await safe_call(handlers["/rag"], ["load", "db_a"], console=console)
        rag_mgr.aload_database.assert_not_awaited()
        runtime.reload.assert_not_awaited()
        assert "Loaded RAG database: db_a" in console.export_text()

        # Unload active DB reloads and prints confirmation.
        await safe_call(handlers["/rag"], ["unload"], console=console)
        rag_mgr.aunload.assert_awaited_once()
        runtime.reload.assert_awaited_once()
        assert "Unloaded RAG database: db_a" in console.export_text()

        # Delete inactive DB does not reload; delete active DB reloads.
        rag_mgr.current_database = "db_a"
        runtime.reload.reset_mock()
        await safe_call(handlers["/rag"], ["delete", "other_db"], console=console)
        rag_mgr.adelete_database.assert_awaited_once_with("other_db")
        runtime.reload.assert_not_awaited()
        assert "Deleted RAG database: other_db" in console.export_text()

        rag_mgr.adelete_database.reset_mock()
        await safe_call(handlers["/rag"], ["delete", "db_a"], console=console)
        rag_mgr.adelete_database.assert_awaited_once_with("db_a")
        runtime.reload.assert_awaited_once()
        assert "Deleted RAG database: db_a" in console.export_text()

    async def test_repl_rag_reload_failure_rolls_back_manager_state(self) -> None:
        console = recording_console()
        rag_mgr = MagicMock(current_database=None)
        rag_mgr.aload_database = AsyncMock(side_effect=lambda name: setattr(rag_mgr, "current_database", name))
        rag_mgr.aunload = AsyncMock(side_effect=lambda: setattr(rag_mgr, "current_database", None))
        rag_mgr.adelete_database = AsyncMock(side_effect=lambda _name: setattr(rag_mgr, "current_database", None))
        rag_ctx = MagicMock(rag_manager=rag_mgr, console=console)
        rag_ctx.aresolve_database = AsyncMock(side_effect=lambda name: name)
        runtime = MagicMock(reload=AsyncMock(side_effect=RuntimeError("graph boom")))
        handlers = _repl_handlers(runtime=runtime, get_rag_ctx=lambda: rag_ctx, console=console)

        # Load from None fails on reload -> rolls back via aunload() and does NOT print green confirmation.
        await safe_call(handlers["/rag"], ["load", "db_a"], console=console)
        rag_mgr.aunload.assert_awaited_once()
        out_load = console.export_text()
        assert "graph boom" in out_load
        assert "Loaded RAG database" not in out_load

        # Load switching db_a -> db_b fails on reload -> restores db_a via aload_database.
        rag_mgr.current_database = "db_a"
        rag_mgr.aload_database.reset_mock()
        await safe_call(handlers["/rag"], ["load", "db_b"], console=console)
        assert [c.args for c in rag_mgr.aload_database.await_args_list] == [("db_b",), ("db_a",)]
        out_switch = console.export_text()
        assert "graph boom" in out_switch
        assert "Loaded RAG database" not in out_switch

        # Unload active DB fails on reload -> restores previous active DB and does NOT print green confirmation.
        rag_mgr.current_database = "db_a"
        rag_mgr.aload_database.reset_mock()
        await safe_call(handlers["/rag"], ["unload"], console=console)
        rag_mgr.aload_database.assert_awaited_once_with("db_a")
        out_unload = console.export_text()
        assert "graph boom" in out_unload
        assert "Unloaded RAG database" not in out_unload

        # Rollback restore failure falls back to best-effort aunload() without masking original reload error.
        rag_mgr.current_database = "db_a"
        rag_mgr.aload_database = AsyncMock(side_effect=[None, RAGError("restore boom")])
        rag_mgr.aunload.reset_mock()
        await safe_call(handlers["/rag"], ["load", "db_b"], console=console)
        rag_mgr.aunload.assert_awaited_once()
        out_rollback_fail = console.export_text()
        assert "graph boom" in out_rollback_fail
        assert "restore boom" not in out_rollback_fail

        # CancelledError during reload runs rollback and propagates without being swallowed.
        rag_mgr.current_database = None
        rag_mgr.aload_database = AsyncMock(side_effect=lambda name: setattr(rag_mgr, "current_database", name))
        rag_mgr.aunload.reset_mock()
        runtime.reload = AsyncMock(side_effect=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            await safe_call(handlers["/rag"], ["load", "db_a"], console=console)
        rag_mgr.aunload.assert_awaited_once()

    async def test_repl_rag_add_rejects_unknown_flags_and_accepts_dir_flag(self) -> None:
        console = recording_console()
        rag_ctx = MagicMock()
        handlers = _repl_handlers(console=console, get_rag_ctx=lambda: rag_ctx)

        with (
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_file", AsyncMock()) as mock_add_file,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_directory", AsyncMock()) as mock_add_dir,
        ):
            # Unknown flags must be rejected instead of concatenated into target_path.
            for bad_args in (
                ["add", "--recursive", "my_folder"],
                ["add", "my_folder", "-d"],
                ["add", "--dir"],
            ):
                with self.subTest(bad_args=bad_args):
                    await safe_call(handlers["/rag"], bad_args, console=console)
                    assert "Usage: /rag add <path> [--dir]" in console.export_text()
            mock_add_file.assert_not_awaited()
            mock_add_dir.assert_not_awaited()

            # Valid file and directory forms (leading or trailing --dir).
            await safe_call(handlers["/rag"], ["add", "my_file.txt"], console=console)
            mock_add_file.assert_awaited_once_with(rag_ctx, "my_file.txt")

            await safe_call(handlers["/rag"], ["add", "my_folder", "--dir"], console=console)
            mock_add_dir.assert_awaited_once_with(rag_ctx, "my_folder")

            mock_add_dir.reset_mock()
            await safe_call(handlers["/rag"], ["add", "--dir", "my", "folder"], console=console)
            mock_add_dir.assert_awaited_once_with(rag_ctx, "my folder")

    def test_ensure_model_configured_available_and_latest_isolation(self) -> None:
        settings = Settings()
        settings.model.name = "qwen3:32b"
        mock_m1 = MagicMock(model="qwen3:32b", size=1024**3 * 10)
        with patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m1])):
            ensure_model_configured(settings, console=Console(file=io.StringIO()))
            assert settings.model.name == "qwen3:32b"

        # `:latest` updates both runtime & persisted settings and saves persisted_settings (not CLI overrides).
        persisted = Settings()
        persisted.model.name = "llama3"
        persisted.runtime.allow_traversal = False
        runtime_settings = Settings()
        runtime_settings.model.name = "llama3"
        runtime_settings.runtime.allow_traversal = True
        mock_latest = MagicMock(model="llama3:latest", size=1024**3 * 5)

        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_latest])),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save,
        ):
            ensure_model_configured(
                runtime_settings,
                console=Console(file=io.StringIO()),
                persisted_settings=persisted,
            )
            assert runtime_settings.model.name == "llama3:latest"
            assert persisted.model.name == "llama3:latest"
            assert persisted.runtime.allow_traversal is False
            mock_save.assert_called_once_with(persisted)

        # CLI `--model llama3` override resolves runtime to `:latest` without touching persisted_settings.
        persisted_diff = Settings()
        persisted_diff.model.name = "gemma4:26b"
        cli_override = Settings()
        cli_override.model.name = "llama3"
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_latest])),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_cli,
        ):
            ensure_model_configured(
                cli_override,
                console=Console(file=io.StringIO()),
                persisted_settings=persisted_diff,
            )
            assert cli_override.model.name == "llama3:latest"
            assert persisted_diff.model.name == "gemma4:26b"
            mock_save_cli.assert_not_called()

        # Whitespace-padded model name is normalized on runtime (and saved when matching persisted).
        persisted_ws = Settings()
        persisted_ws.model.name = "  qwen3:32b  "
        runtime_ws = Settings()
        runtime_ws.model.name = "  qwen3:32b  "
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m1])),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_ws,
        ):
            ensure_model_configured(
                runtime_ws,
                console=Console(file=io.StringIO()),
                persisted_settings=persisted_ws,
            )
            assert runtime_ws.model.name == "qwen3:32b"
            assert persisted_ws.model.name == "qwen3:32b"
            mock_save_ws.assert_called_once_with(persisted_ws)

        # Whitespace-padded CLI override normalizes runtime only and leaves persisted untouched.
        persisted_keep = Settings()
        persisted_keep.model.name = "gemma4:26b"
        cli_ws = Settings()
        cli_ws.model.name = "  qwen3:32b  "
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m1])),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_keep,
        ):
            ensure_model_configured(
                cli_ws,
                console=Console(file=io.StringIO()),
                persisted_settings=persisted_keep,
            )
            assert cli_ws.model.name == "qwen3:32b"
            assert persisted_keep.model.name == "gemma4:26b"
            mock_save_keep.assert_not_called()

    def test_ensure_model_configured_non_tty_raises_clear_hint(self) -> None:
        mock_m = MagicMock(model="tool-llm:7b", size=1024**3 * 4)

        for configured, expected_fragment in (
            ("", "No model is currently configured"),
            ("missing:7b", "Configured model 'missing:7b' is not available"),
        ):
            with self.subTest(configured=configured):
                settings = Settings()
                settings.model.name = configured
                console = recording_console()
                with (
                    patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_m])),
                    patch("sys.stdin.isatty", return_value=False),
                    pytest.raises(ModelCapabilityError) as cm,
                ):
                    ensure_model_configured(settings, console=console)
                assert expected_fragment in str(cm.value)
                assert "--model" in str(cm.value)

    def test_ensure_model_configured_interactive_selection_and_rejects_toolless_model(self) -> None:
        persisted = Settings()
        persisted.model.name = "missing:2b"
        persisted.runtime.builtin_tool_timeout = 30
        runtime_settings = Settings()
        runtime_settings.model.name = "missing:2b"
        runtime_settings.runtime.builtin_tool_timeout = 90

        mock_toolless = MagicMock(model="simple-llm:7b", size=1024**3 * 4)
        mock_capable = MagicMock(model="tool-llm:7b", size=1024**3 * 8)

        async def _supports(name: str, _url: str) -> bool:
            return name == "tool-llm:7b"

        console = recording_console()
        with (
            patch(
                "ollama_agent.interfaces.commands.models._list_models",
                AsyncMock(return_value=[mock_toolless, mock_capable]),
            ),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", side_effect=_supports),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save,
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["invalid", "1", "tool-llm:7b"]),
        ):
            ensure_model_configured(runtime_settings, console=console, persisted_settings=persisted)
            # Toolless model "1" was rejected and re-prompted; capable model was selected & saved to persisted.
            assert runtime_settings.model.name == "tool-llm:7b"
            assert persisted.model.name == "tool-llm:7b"
            assert persisted.runtime.builtin_tool_timeout == 30
            mock_save.assert_called_once_with(persisted)
            out = console.export_text()
            assert "Invalid selection" in out
            assert "✗" in out
            assert "✓" in out
            assert "does not support tools" in out

        # Selecting only a toolless model and hitting EOF exits cleanly without saving.
        settings_eof = Settings()
        settings_eof.model.name = ""
        console_eof = recording_console()
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_toolless])),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=False)),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_eof,
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["1", EOFError()]),
            pytest.raises(SystemExit) as cm,
        ):
            ensure_model_configured(settings_eof, console=console_eof)
        assert cm.value.code == 1
        mock_save_eof.assert_not_called()
        assert settings_eof.model.name == ""

        # Mistyped CLI `--model` override falls back interactively without overwriting persisted_settings.
        persisted_valid = Settings()
        persisted_valid.model.name = "gemma4:26b"
        cli_typo = Settings()
        cli_typo.model.name = "typo:7b"
        console_typo = recording_console()
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_capable])),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=True)),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_typo,
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="1"),
        ):
            ensure_model_configured(cli_typo, console=console_typo, persisted_settings=persisted_valid)
        assert cli_typo.model.name == "tool-llm:7b"
        assert persisted_valid.model.name == "gemma4:26b"
        mock_save_typo.assert_not_called()
        assert "Using model 'tool-llm:7b' for this session." in console_typo.export_text()

        # KeyboardInterrupt during interactive selection propagates (for SIGINT exit code 130 in main).
        settings_sigint = Settings()
        settings_sigint.model.name = ""
        console_sigint = recording_console()
        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[mock_capable])),
            patch("ollama_agent.interfaces.commands.models.model_supports_tools", AsyncMock(return_value=True)),
            patch("ollama_agent.interfaces.commands.models.save_settings") as mock_save_sigint,
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            ensure_model_configured(settings_sigint, console=console_sigint)
        mock_save_sigint.assert_not_called()

    def test_ensure_model_configured_no_models_and_transport_errors_raise(self) -> None:
        settings = Settings()
        console = Console(file=io.StringIO())

        with (
            patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(return_value=[])),
            pytest.raises(ModelCapabilityError) as cm,
        ):
            ensure_model_configured(settings, console=console)
        assert "No models found in Ollama" in str(cm.value)

        for err in (ConnectionError("Refused"), httpx.TimeoutException("timed out")):
            with (
                self.subTest(err=type(err).__name__),
                patch("ollama_agent.interfaces.commands.models._list_models", AsyncMock(side_effect=err)),
                pytest.raises(ModelCapabilityError) as cm2,
            ):
                ensure_model_configured(settings, console=console)
            assert "Could not connect to Ollama" in str(cm2.value)

    def test_repl_subcommands_error_and_markup_edge_cases(self) -> None:
        console = recording_console()
        env = make_repl_environment(console=console)
        handlers = build_repl_handlers(env)

        for handler_name in ("handle_agents", "handle_mcp", "handle_task", "handle_skill", "handle_rag"):
            with self.subTest(handler=handler_name):
                getattr(env, handler_name)(["x[/y]z"])
                assert "x[/y]z" in console.export_text()

        checks = [
            ("/mcp", ["unknown_sub"], "Unknown mcp subcommand"),
            ("/model", ["set"], "Usage: /model"),
            ("/model", ["a", "b", "c"], "Usage: /model"),
            ("/effort", ["set"], "Usage: /effort [list | set <level>]"),
            ("/effort", ["a", "b", "c"], "Usage: /effort [list | set <level>]"),
            ("/context", ["set"], "Usage: /context [list | set <size>]"),
            ("/context", ["a", "b", "c"], "Usage: /context [list | set <size>]"),
            ("/params", ["set", "temperature"], "Usage: /params"),
            ("/params", ["unknown"], "Usage: /params"),
            ("/task", ["delete"], "Usage: /task delete"),
            ("/task", ["unknown_sub"], "Usage: /task [list | create | run <id> | delete <id>]"),
            ("/skill", ["show"], "Usage: /skill show <name>"),
            ("/skill", ["delete"], "Usage: /skill delete <name>"),
            ("/skill", ["unknown_sub"], "Usage: /skill [list | show <name> | create | delete <name>]"),
            ("/session", ["search"], "Usage: /session search"),
            ("/session", ["delete"], "Usage: /session delete"),
            (
                "/session",
                ["unknown_sub"],
                "Usage: /session [list | new | resume <id> | search <query> | delete <id> | export <id>]",
            ),
            ("/rag", ["create"], "Usage: /rag create"),
            ("/rag", ["delete"], "Usage: /rag delete"),
            ("/rag", ["load"], "Usage: /rag load"),
            ("/rag", ["add"], "Usage: /rag add"),
            ("/rag", ["unknown_sub"], "Unknown rag subcommand"),
        ]
        for cmd, args, expected in checks:
            with self.subTest(cmd=cmd, args=args):
                handlers[cmd](args)
                assert expected in " ".join(console.export_text().split())
