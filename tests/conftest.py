from __future__ import annotations

import atexit
import contextlib
import io
import os
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

# Must happen BEFORE any `ollama_agent` import: settings/paths.py resolves APP_DIR from
# Path.home() at import time and binds it as a default argument, so redirecting HOME
# afterwards would be too late. Without this the suite creates directories in the
# developer's real ~/.ollama-agent and can reach real MCP servers over the network.
_TMP_HOME = tempfile.mkdtemp(prefix="ollama-agent-tests-")
os.environ["HOME"] = _TMP_HOME
os.environ["USERPROFILE"] = _TMP_HOME
atexit.register(shutil.rmtree, _TMP_HOME, ignore_errors=True)

import pytest  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.runnables import Runnable  # noqa: E402
from rich.console import Console  # noqa: E402

from ollama_agent.agent import AgentRuntime  # noqa: E402
from ollama_agent.agent.builtin_tools import reset_tool_state  # noqa: E402
from ollama_agent.core import OllamaChatModel  # noqa: E402
from ollama_agent.i18n import set_locale  # noqa: E402
from ollama_agent.interfaces.commands.dispatch import REPLEnvironment  # noqa: E402
from ollama_agent.interfaces.tui import OllamaREPL  # noqa: E402
from ollama_agent.settings import HITLSettings  # noqa: E402


class FakeToolChatModel(GenericFakeChatModel):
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


def recording_console() -> Console:
    """A Console that records output so assertions can read it back."""
    return Console(file=io.StringIO(), record=True)


@pytest.fixture(autouse=True)
def _reset_global_state() -> Iterator[None]:
    """Restore the process-wide tool state and locale after every test."""
    reset_tool_state()
    yield
    reset_tool_state()
    set_locale("en")


@contextlib.contextmanager
def patch_build_graph_deps(
    *,
    instructions: str = "base",
    model: object = None,
    mcp_tools: list[Any] | None = None,
    has_global_agents: bool = False,
    project_agents: Path | None = None,
    sqlite_checkpointer: object = None,
    deep_agent_return: object = None,
    patch_summarization: bool = True,
) -> Iterator[SimpleNamespace]:
    """Hermetically patch external dependencies of ``AgentRuntime._build_graph``."""
    if model is None:
        model = MagicMock(spec=OllamaChatModel)
        model.profile = None
        model.num_ctx = 8192
        model.effective_params = {}
        model.show_info = None
    sql_cp = sqlite_checkpointer if sqlite_checkpointer is not None else MagicMock()
    deep_agent = deep_agent_return if deep_agent_return is not None else MagicMock()

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("ollama_agent.agent.agent.load_instructions", return_value=instructions))
        ensure_tools = stack.enter_context(patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()))
        build_model = stack.enter_context(
            patch("ollama_agent.agent.agent.build_model_from_settings", AsyncMock(return_value=model))
        )
        load_mcp = stack.enter_context(
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=list(mcp_tools or ())))
        )
        stack.enter_context(patch("ollama_agent.agent.agent.ensure_agent_dirs", MagicMock()))
        stack.enter_context(
            patch(
                "ollama_agent.agent.agent.locate_agents_files",
                MagicMock(return_value=(has_global_agents, project_agents)),
            )
        )
        if patch_summarization:
            stack.enter_context(
                patch("ollama_agent.agent.agent.create_summarization_tool_middleware", return_value=MagicMock())
            )
        create_deep = stack.enter_context(patch("ollama_agent.agent.agent.create_deep_agent", return_value=deep_agent))
        mock_sql_cp = stack.enter_context(
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=sql_cp))
        )
        yield SimpleNamespace(
            create_deep_agent=create_deep,
            build_model=build_model,
            ensure_tools=ensure_tools,
            load_mcp=load_mcp,
            sqlite_checkpointer=mock_sql_cp,
            model=model,
            sql_cp=sql_cp,
        )


def make_mock_runtime(**overrides: Any) -> MagicMock:
    """A mocked AgentRuntime whose async surface is genuinely awaitable.

    ``MagicMock()`` auto-creates *sync* children, so a real ``await runtime.ensure_graph()``
    would raise TypeError. Every coroutine the app awaits is pre-wired here so the
    TUI exercises its real control flow instead of silently skipping it.
    """
    runtime = MagicMock()
    runtime.ensure_graph = AsyncMock()
    runtime.reload = AsyncMock()
    runtime.graph.aget_state = AsyncMock(return_value=MagicMock(interrupts=[]))

    def _reset_approvals() -> None:
        runtime.auto_approved_tools.clear()

    runtime.get_pending_interrupts = AsyncMock(return_value=())
    runtime.reset_session_approvals = MagicMock(side_effect=_reset_approvals)
    runtime.get_thread_messages = AsyncMock(return_value=[])
    runtime.count_effective_tokens = AsyncMock(return_value=0)
    runtime.settings.model.name = "qwen2.5-coder:32b"
    runtime.settings.model.reasoning_effort = "high"
    runtime.settings.model.context_window = 16384
    runtime.settings.runtime.collapse_thinking = True
    runtime.settings.hitl = HITLSettings()
    runtime.effective_context_window = 16384
    runtime.thread_id = "session_001"
    runtime.last_context_tokens = 512
    runtime.yolo_mode = False
    runtime.stealth_mode = False
    runtime.interactive = True
    runtime.auto_approved_tools = set()
    for name, value in overrides.items():
        setattr(runtime, name, value)
    return runtime


def make_mock_repl(**overrides: Any) -> MagicMock:
    """A mocked OllamaREPL wrapping a :func:`make_mock_runtime`."""
    repl = MagicMock()
    repl.runtime = make_mock_runtime()
    repl.console = recording_console()
    repl._rag_ctx = None
    repl._handle_new_session.side_effect = lambda: OllamaREPL._handle_new_session(repl)
    repl._handle_queue_cmd.side_effect = lambda args: OllamaREPL._handle_queue_cmd(repl, args)
    repl._handle_queue_rm.side_effect = lambda queue, pos_str: OllamaREPL._handle_queue_rm(repl, queue, pos_str)
    for name, value in overrides.items():
        setattr(repl, name, value)
    return repl


def make_repl_environment(**overrides: Any) -> REPLEnvironment:
    """Build a fully-stubbed REPLEnvironment for dispatch tests.

    Every collaborator is mocked so tests can override just the one under test
    (``runtime``, ``task_ctx``, ...) without repeating the whole wiring.
    """
    runtime = make_mock_runtime()
    runtime.settings.model.name = "gemma4:26b"
    runtime.settings.model.base_url = "http://localhost:11434"
    runtime.thread_id = ""
    kwargs: dict[str, Any] = {
        "runtime": runtime,
        "task_ctx": MagicMock(),
        "skills_ctx": MagicMock(),
        "get_rag_ctx": MagicMock(),
        "console": recording_console(),
        "handle_yolo": lambda _: None,
        "handle_stealth": lambda _: None,
        "handle_queue": lambda _: None,
    }
    kwargs.update(overrides)
    return REPLEnvironment(**kwargs)
