from __future__ import annotations

import asyncio
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import patch_build_graph_deps
from langgraph.checkpoint.memory import MemorySaver
from rich.text import Text

from ollama_agent.agent import AgentRuntime
from ollama_agent.interfaces.commands.registry import is_immediate_command
from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.completion import slash_completions
from ollama_agent.interfaces.tui.widgets import AgentHeader


class TestStealthMode(unittest.IsolatedAsyncioTestCase):
    """Unit tests for stealth mode functionality and visual indicators."""

    async def test_stealth_checkpointer_selection(self) -> None:
        sqlite_cp = MagicMock()
        with patch_build_graph_deps(sqlite_checkpointer=sqlite_cp) as deps:
            runtime_normal = AgentRuntime(stealth_mode=False)
            await runtime_normal._build_graph()
            deps.sqlite_checkpointer.assert_awaited_once()
            assert deps.create_deep_agent.call_args.kwargs["checkpointer"] is sqlite_cp

            deps.sqlite_checkpointer.reset_mock()
            runtime_stealth = AgentRuntime(stealth_mode=True)
            await runtime_stealth._build_graph()
            deps.sqlite_checkpointer.assert_not_awaited()
            cp1 = deps.create_deep_agent.call_args.kwargs["checkpointer"]
            assert isinstance(cp1, MemorySaver)

            await runtime_stealth._build_graph()
            cp2 = deps.create_deep_agent.call_args.kwargs["checkpointer"]
            assert cp1 is cp2

    async def test_handle_stealth_command_toggle_and_values(self) -> None:
        runtime: Any = AgentRuntime(stealth_mode=False)
        repl = OllamaREPL(runtime=runtime)

        with patch.object(AgentRuntime, "reload", AsyncMock()) as mock_reload:
            res = await repl.apply_stealth([])
            assert runtime.stealth_mode
            mock_reload.assert_awaited_once()
            assert "Stealth mode is now on" in res

            mock_reload.reset_mock()
            res = await repl.apply_stealth([])
            assert not runtime.stealth_mode
            mock_reload.assert_awaited_once()
            assert "Stealth mode is now off" in res

            for val in ("on", "true", "yes", "1"):
                mock_reload.reset_mock()
                await repl.apply_stealth([val])
                assert runtime.stealth_mode
                mock_reload.assert_awaited_once()

            for val in ("off", "false", "no", "0"):
                mock_reload.reset_mock()
                await repl.apply_stealth([val])
                assert not runtime.stealth_mode
                mock_reload.assert_awaited_once()

            mock_reload.reset_mock()
            res = await repl.apply_stealth(["invalid_arg"])
            assert not runtime.stealth_mode
            mock_reload.assert_not_awaited()
            assert "Usage: /stealth [on|off]" in Text.from_markup(res).plain

    async def test_apply_stealth_rolls_back_on_reload_failure_and_cancellation(self) -> None:
        runtime: Any = AgentRuntime(stealth_mode=False)
        repl = OllamaREPL(runtime=runtime)

        with (
            patch.object(AgentRuntime, "reload", AsyncMock(side_effect=RuntimeError("reload boom"))),
            pytest.raises(RuntimeError, match="reload boom"),
        ):
            await repl.apply_stealth(["on"])
        assert not runtime.stealth_mode

        runtime.stealth_mode = True
        with (
            patch.object(AgentRuntime, "reload", AsyncMock(side_effect=asyncio.CancelledError())),
            pytest.raises(asyncio.CancelledError),
        ):
            await repl.apply_stealth(["off"])
        assert runtime.stealth_mode

    def test_queued_command_and_autocomplete(self) -> None:
        assert not is_immediate_command("/stealth")
        assert not is_immediate_command("/stealth on")
        assert not is_immediate_command("/stealth off")

        root_cmds = [cmd for cmd, _ in slash_completions("/stealth", MagicMock(), ())]
        assert "/stealth" in root_cmds

        sub_cmds = [cmd for cmd, _ in slash_completions("/stealth ", MagicMock(), ())]
        assert "/stealth on" in sub_cmds
        assert "/stealth off" in sub_cmds

    def test_agent_header_badges(self) -> None:
        runtime = AgentRuntime(stealth_mode=False, yolo_mode=False)
        repl = MagicMock()
        repl.runtime = runtime
        repl._rag_ctx = None
        repl.active_rag_database = None

        header = AgentHeader(repl=repl)
        header.update = MagicMock()  # type: ignore[method-assign]

        header.update_header()
        rendered_text = str(header.update.call_args[0][0])
        assert "YOLO: ON" not in rendered_text
        assert "STEALTH: ON" not in rendered_text
        assert "YOLO" not in rendered_text
        assert "STEALTH" not in rendered_text

        runtime.yolo_mode = True
        runtime.stealth_mode = False
        header.update_header()
        rendered_text = str(header.update.call_args[0][0])
        assert "YOLO: ON" in rendered_text
        assert "STEALTH: ON" not in rendered_text
        assert "STEALTH" not in rendered_text

        runtime.yolo_mode = False
        runtime.stealth_mode = True
        header.update_header()
        rendered_text = str(header.update.call_args[0][0])
        assert "YOLO: ON" not in rendered_text
        assert "YOLO" not in rendered_text
        assert "STEALTH: ON" in rendered_text

        runtime.yolo_mode = True
        runtime.stealth_mode = True
        header.update_header()
        rendered_text = str(header.update.call_args[0][0])
        assert "YOLO: ON" in rendered_text
        assert "STEALTH: ON" in rendered_text
