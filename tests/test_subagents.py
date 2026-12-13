from __future__ import annotations

import asyncio
import io
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import jinja2
import pytest
from rich.console import Console

from ollama_agent.agent.builtin_tools import BUILTIN_TOOLS, ask_user, rag_search, set_rag_manager
from ollama_agent.agent.hitl import DEFAULT_ALLOWED_DECISIONS
from ollama_agent.agent.middleware import RAGMiddleware, stream_tool_events_mw
from ollama_agent.agent.subagents import build_subagents
from ollama_agent.core import ModelCapabilityError
from ollama_agent.interfaces.commands.agents import list_subagents
from ollama_agent.mcp.loader import MCPConfigError
from ollama_agent.settings.config import (
    ModelSettings,
    Settings,
    SubAgentMCPServer,
    SubAgentSettings,
)


class TestSubAgents(unittest.IsolatedAsyncioTestCase):
    """Unit tests for subagent building, concurrency, listing, and Jinja2 templating."""

    async def test_build_subagents_jinja2_rendering(self) -> None:
        ms = ModelSettings(
            name="qwen3:32b",
            base_url="http://localhost:11434",
            reasoning_effort="high",
        )
        sa_list = [
            SubAgentSettings(
                name="researcher",
                description="Web research analyst",
                system_prompt=(
                    "You are {{ subagent.name }}, a {{ subagent.description }}.\n"
                    "Base model: {{ model_settings.name }}.\n"
                    "{% if model_settings.reasoning_effort == 'high' %}"
                    "Reasoning mode: DEEP."
                    "{% endif %}"
                ),
            )
        ]
        mock_model = MagicMock()

        with patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)):
            specs = await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)
            assert len(specs) == 1
            assert specs[0]["name"] == "researcher"
            assert specs[0]["description"] == "Web research analyst"

            prompt = specs[0]["system_prompt"]
            assert "You are researcher, a Web research analyst." in prompt
            assert "Base model: qwen3:32b." in prompt
            assert "Reasoning mode: DEEP." in prompt
            assert "ENVIRONMENT" in prompt
            assert "Operating System:" in prompt
            assert "Working Directory:" not in prompt

    async def test_build_subagents_jinja2_strict_undefined_raises(self) -> None:
        ms = ModelSettings(name="qwen3:32b")
        sa_list = [
            SubAgentSettings(
                name="coder",
                description="Writes code",
                system_prompt="Invalid: {{ non_existent_variable }}",
            )
        ]
        with pytest.raises(jinja2.UndefinedError):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

    async def test_build_subagents_valid_and_reuses_parent_show_info(self) -> None:
        ms = ModelSettings(name="gemma4:26b", base_url="http://localhost:11434")
        sa_list = [
            SubAgentSettings(
                name="coder",
                description="Writes code",
                system_prompt="You are an expert coder.",
            )
        ]
        mock_model = MagicMock()
        parent_show = MagicMock(name="parent_show_info")

        with patch(
            "ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)
        ) as mock_build:
            specs = await build_subagents(
                sa_list,
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                show_info=parent_show,
            )
            assert len(specs) == 1
            assert specs[0]["name"] == "coder"
            assert specs[0]["description"] == "Writes code"
            assert "You are an expert coder." in specs[0]["system_prompt"]
            mock_build.assert_awaited_once_with(ms, name=None, context_window=None, show_info=parent_show)

    async def test_build_subagents_custom_model_and_context(self) -> None:
        ms = ModelSettings(name="default_model:latest", base_url="http://localhost:11434", context_window=8192)
        sa_list = [
            SubAgentSettings(
                name="specialist",
                description="Custom model subagent",
                system_prompt="Specialist instructions.",
                model="deepseek-r1:70b",
                context_window=32768,
            )
        ]
        custom_show = MagicMock(name="custom_show_info")
        mock_model = MagicMock(show_info=custom_show)
        parent_show = MagicMock(name="parent_show_info")

        with (
            patch("ollama_agent.agent.subagents.ensure_model_supports_tools", AsyncMock()) as mock_ensure,
            patch(
                "ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)
            ) as mock_build,
        ):
            specs = await build_subagents(
                sa_list,
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                show_info=parent_show,
            )
            assert len(specs) == 1
            mock_build.assert_awaited_once_with(
                ms,
                name="deepseek-r1:70b",
                context_window=32768,
                show_info=None,
            )
            mock_ensure.assert_awaited_once_with(
                "deepseek-r1:70b",
                "http://localhost:11434",
                show_info=custom_show,
            )

    async def test_build_subagents_builds_concurrently_and_preserves_order(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(name="first", description="First", system_prompt="First."),
            SubAgentSettings(name="second", description="Second", system_prompt="Second."),
        ]
        started = asyncio.Event()
        both_running = False

        async def slow_build(
            _ms: ModelSettings,
            *,
            name: str | None = None,
            context_window: int | str | None = None,
            show_info: object = None,
        ) -> MagicMock:
            nonlocal both_running
            _ = name, context_window, show_info
            if not started.is_set():
                started.set()
                await asyncio.sleep(0.02)
            else:
                both_running = True
            return MagicMock()

        with patch("ollama_agent.agent.subagents.build_model_from_settings", side_effect=slow_build):
            specs = await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

        assert both_running is True
        assert [s["name"] for s in specs] == ["first", "second"]

    async def test_build_subagents_with_mcp_servers(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="mcp_agent",
                description="Agent with MCP tools",
                system_prompt="MCP instructions.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            )
        ]
        mock_model = MagicMock()
        mock_tool = MagicMock()
        mock_tool.name = "git_status"

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)),
            patch(
                "ollama_agent.agent.subagents.load_subagent_mcp_tools", AsyncMock(return_value=[mock_tool])
            ) as mock_mcp,
        ):
            specs = await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)
            assert len(specs) == 1
            assert "tools" in specs[0]
            assert specs[0]["tools"] == [*BUILTIN_TOOLS, ask_user, mock_tool]
            assert specs[0]["middleware"] == [stream_tool_events_mw]
            mock_mcp.assert_awaited_once_with("mcp_agent", sa_list[0].mcp_servers)

            assert "interrupt_on" in specs[0]
            interrupt_on = specs[0]["interrupt_on"]
            assert "git_status" in interrupt_on
            assert "execute" in interrupt_on
            assert "write_file" in interrupt_on
            assert "edit_file" in interrupt_on
            assert "delete" in interrupt_on
            assert "ask_user" in interrupt_on
            assert interrupt_on["git_status"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["delete"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)
            assert interrupt_on["ask_user"]["allowed_decisions"] == ["respond"]
            assert callable(interrupt_on["git_status"]["when"])
            assert interrupt_on["git_status"]["when"](MagicMock())

    async def test_build_subagents_with_custom_should_interrupt(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="mcp_agent",
                description="Agent with MCP tools",
                system_prompt="MCP instructions.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            )
        ]
        mock_model = MagicMock()
        mock_tool = MagicMock()
        mock_tool.name = "git_commit"

        custom_policy = MagicMock(return_value=False)

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)),
            patch("ollama_agent.agent.subagents.load_subagent_mcp_tools", AsyncMock(return_value=[mock_tool])),
        ):
            specs = await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=custom_policy)
            assert len(specs) == 1
            interrupt_on = specs[0]["interrupt_on"]
            assert "git_commit" in interrupt_on
            when_fn = interrupt_on["git_commit"]["when"]
            mock_req = MagicMock()
            assert not when_fn(mock_req)
            custom_policy.assert_called_once_with(mock_req)

    async def test_build_subagents_without_mcp_servers_always_wires_tools_and_interrupt_on(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="plain_agent",
                description="Agent without MCP tools",
                system_prompt="Plain instructions.",
                mcp_servers=[],
            )
        ]
        mock_model = MagicMock()

        with patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)):
            specs = await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)
            assert len(specs) == 1
            assert specs[0]["tools"] == [*BUILTIN_TOOLS, ask_user]
            assert "interrupt_on" in specs[0]
            assert "execute" in specs[0]["interrupt_on"]
            assert "write_file" in specs[0]["interrupt_on"]
            assert "edit_file" in specs[0]["interrupt_on"]
            assert "delete" in specs[0]["interrupt_on"]
            assert "ask_user" in specs[0]["interrupt_on"]

    async def test_build_subagents_interactive_flag_controls_ask_user(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="worker",
                description="Worker agent",
                system_prompt="Work.",
            )
        ]
        ask_policy = MagicMock(return_value=True)

        with patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=MagicMock())):
            interactive_specs = await build_subagents(
                sa_list,
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                should_interrupt_ask_user=ask_policy,
                interactive=True,
            )
            assert ask_user in interactive_specs[0]["tools"]
            assert interactive_specs[0]["interrupt_on"]["ask_user"]["allowed_decisions"] == ["respond"]
            assert interactive_specs[0]["interrupt_on"]["ask_user"]["when"] is ask_policy

            non_interactive_specs = await build_subagents(
                sa_list,
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                should_interrupt_ask_user=ask_policy,
                interactive=False,
            )
            assert ask_user not in non_interactive_specs[0]["tools"]
            assert "ask_user" not in non_interactive_specs[0]["interrupt_on"]

    async def test_build_subagents_merges_hitl_tools_and_subagent_interrupt_on(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="restricted",
                description="Restricted agent",
                system_prompt="Prompt.",
                interrupt_on={
                    "write_file": False,
                    "execute": ["approve", "reject"],
                    "read_file": True,
                },
            )
        ]

        with patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=MagicMock())):
            specs = await build_subagents(
                sa_list,
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                hitl_tools={
                    "edit_file": False,
                    "execute": ["approve", "edit", "reject"],
                    "delete": ["approve", "reject"],
                },
            )

        interrupt_on = specs[0]["interrupt_on"]
        assert "edit_file" not in interrupt_on
        assert "write_file" not in interrupt_on
        assert interrupt_on["execute"]["allowed_decisions"] == ["approve", "reject"]
        assert interrupt_on["delete"]["allowed_decisions"] == ["approve", "reject"]
        assert interrupt_on["read_file"]["allowed_decisions"] == list(DEFAULT_ALLOWED_DECISIONS)

    async def test_build_subagents_ask_user_disabled_by_hitl_tools_or_subagent_override(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        plain = SubAgentSettings(name="worker", description="Worker", system_prompt="Work.")
        disabled_sa = SubAgentSettings(
            name="silent",
            description="Silent worker",
            system_prompt="Work silently.",
            interrupt_on={"ask_user": False},
        )
        reenabled_sa = SubAgentSettings(
            name="chatty",
            description="Chatty worker",
            system_prompt="Ask when unsure.",
            interrupt_on={"ask_user": ["respond"]},
        )

        with patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=MagicMock())):
            specs_global = await build_subagents(
                [plain, reenabled_sa],
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                hitl_tools={"ask_user": False},
                interactive=True,
            )
            assert ask_user not in specs_global[0]["tools"]
            assert "ask_user" not in specs_global[0]["interrupt_on"]
            assert ask_user in specs_global[1]["tools"]
            assert specs_global[1]["interrupt_on"]["ask_user"]["allowed_decisions"] == ["respond"]

            specs_sa = await build_subagents(
                [disabled_sa],
                model_settings=ms,
                should_interrupt_tool=lambda _: True,
                interactive=True,
            )
            assert ask_user not in specs_sa[0]["tools"]
            assert "ask_user" not in specs_sa[0]["interrupt_on"]

    async def test_build_subagents_invalid_name_raises(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [SubAgentSettings(name="", description="Missing name", system_prompt="prompt")]
        with pytest.raises(ValueError):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

    async def test_build_subagents_empty_description_raises(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [SubAgentSettings(name="coder", description="", system_prompt="prompt")]
        with pytest.raises(ValueError):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

    async def test_build_subagents_missing_system_prompt_raises(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [SubAgentSettings(name="coder", description="Writes code", system_prompt="")]
        with pytest.raises(ValueError):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

    def test_list_subagents_empty(self) -> None:
        console = Console(file=io.StringIO(), record=True, width=120)
        settings = Settings()
        list_subagents(console, settings)
        output = console.export_text()
        assert "No subagents configured." in output
        assert "Configure subagents in" in output

    def test_list_subagents_populated(self) -> None:
        console = Console(file=io.StringIO(), record=True, width=120)
        settings = Settings()
        settings.subagents = [
            SubAgentSettings(
                name="researcher",
                description="Web research specialist",
                system_prompt="You are a research analyst.",
                model="gemma4:26b",
                context_window=32768,
                mcp_servers=[
                    SubAgentMCPServer(name="brave-search", command="npx"),
                    SubAgentMCPServer(name="fetch", command="uvx"),
                ],
            ),
        ]
        list_subagents(console, settings)
        output = console.export_text()
        assert "Configured Subagents" in output
        assert "researcher" in output
        assert "Web research" in output
        assert "gemma4:26b" in output
        assert "32768" in output
        assert "brave-search, fetch" in output

    def test_list_subagents_inherited_fields(self) -> None:
        console = Console(file=io.StringIO(), record=True, width=120)
        settings = Settings()
        settings.model.name = "qwen3.8:27b"
        settings.model.context_window = 10000
        settings.subagents = [
            SubAgentSettings(
                name="coder",
                description="Code writer",
                system_prompt="You write code.",
                model="",
                context_window=0,
                mcp_servers=[],
            )
        ]
        list_subagents(console, settings)
        output = console.export_text()
        assert "Configured Subagents" in output
        assert "coder" in output
        assert "qwen3.8:27b (inherited)" in output
        assert "10000 (inherited)" in output
        assert "-" in output

    async def test_build_subagents_use_rag_opt_in_controls_rag_tool_and_middleware(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="default_worker",
                description="Default subagent without RAG",
                system_prompt="Prompt",
                mcp_servers=[SubAgentMCPServer(name="srv", command="npx")],
            ),
            SubAgentSettings(
                name="rag_researcher",
                description="RAG-enabled researcher",
                system_prompt="Prompt",
                mcp_servers=[SubAgentMCPServer(name="srv", command="npx")],
                use_rag=True,
            ),
        ]
        mock_rag = MagicMock()
        mock_rag.current_database = "docs"
        mock_mcp_tool = MagicMock(name="mcp_tool")
        set_rag_manager(mock_rag)
        try:
            with (
                patch(
                    "ollama_agent.agent.subagents.build_model_from_settings",
                    AsyncMock(return_value=MagicMock()),
                ),
                patch(
                    "ollama_agent.agent.subagents.load_subagent_mcp_tools",
                    AsyncMock(return_value=[mock_mcp_tool]),
                ),
            ):
                specs = await build_subagents(
                    sa_list,
                    model_settings=ms,
                    should_interrupt_tool=lambda _: True,
                    rag_default_top_k=9,
                )
                assert len(specs) == 2

                # Default use_rag=False omits rag_search and RAGMiddleware even when a RAG DB is active
                default_spec = specs[0]
                assert rag_search not in default_spec["tools"]
                assert mock_mcp_tool in default_spec["tools"]
                assert default_spec["middleware"] == [stream_tool_events_mw]

                # Opt-in use_rag=True includes both rag_search and RAGMiddleware with configured top_k
                rag_spec = specs[1]
                assert rag_search in rag_spec["tools"]
                assert mock_mcp_tool in rag_spec["tools"]
                assert len(rag_spec["middleware"]) == 2
                assert rag_spec["middleware"][0] is stream_tool_events_mw
                assert isinstance(rag_spec["middleware"][1], RAGMiddleware)
                assert rag_spec["middleware"][1].default_top_k == 9
        finally:
            set_rag_manager(None)

    async def test_build_subagents_closes_model_on_tool_capability_error(self) -> None:
        ms = ModelSettings(name="default:8b")
        sa_list = [
            SubAgentSettings(
                name="specialist",
                description="Specialist",
                system_prompt="Prompt.",
                model="no-tools:7b",
            )
        ]
        mock_model = MagicMock()
        mock_model.aclose = AsyncMock()

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)),
            patch(
                "ollama_agent.agent.subagents.ensure_model_supports_tools",
                AsyncMock(side_effect=ModelCapabilityError("no tools")),
            ),
            pytest.raises(ModelCapabilityError, match="no tools"),
        ):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

        mock_model.aclose.assert_awaited_once()

    async def test_build_subagents_closes_model_on_mcp_error(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(
                name="mcp_agent",
                description="MCP agent",
                system_prompt="Prompt.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            )
        ]
        mock_model = MagicMock()
        mock_model.aclose = AsyncMock()

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", AsyncMock(return_value=mock_model)),
            patch(
                "ollama_agent.agent.subagents.load_subagent_mcp_tools",
                AsyncMock(side_effect=MCPConfigError("mcp failed")),
            ),
            pytest.raises(MCPConfigError, match="mcp failed"),
        ):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

        mock_model.aclose.assert_awaited_once()

    async def test_build_subagents_closes_completed_sibling_models_on_failure(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(name="fast_ok", description="Fast", system_prompt="Fast."),
            SubAgentSettings(
                name="failing_mcp",
                description="Failing",
                system_prompt="Fail.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            ),
        ]
        ok_model = MagicMock()
        ok_model.aclose = AsyncMock()
        fail_model = MagicMock()
        fail_model.aclose = AsyncMock()
        first_built = asyncio.Event()
        calls = 0

        async def fake_build(*_args: object, **_kwargs: object) -> MagicMock:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_built.set()
                return ok_model
            await first_built.wait()
            return fail_model

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", side_effect=fake_build),
            patch(
                "ollama_agent.agent.subagents.load_subagent_mcp_tools",
                AsyncMock(side_effect=MCPConfigError("sibling mcp failed")),
            ),
            pytest.raises(MCPConfigError, match="sibling mcp failed"),
        ):
            await build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)

        ok_model.aclose.assert_awaited_once()
        fail_model.aclose.assert_awaited_once()

    async def test_build_subagents_closes_models_on_cancellation(self) -> None:
        ms = ModelSettings(name="gemma4:26b")
        sa_list = [
            SubAgentSettings(name="fast_ok", description="Fast", system_prompt="Fast."),
            SubAgentSettings(
                name="slow_mcp",
                description="Slow",
                system_prompt="Slow.",
                mcp_servers=[SubAgentMCPServer(name="git", command="npx")],
            ),
        ]
        ok_model = MagicMock()
        ok_model.aclose = AsyncMock()
        inflight_model = MagicMock()
        inflight_model.aclose = AsyncMock()
        first_built = asyncio.Event()
        in_mcp = asyncio.Event()
        calls = 0

        async def fake_build(*_args: object, **_kwargs: object) -> MagicMock:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_built.set()
                return ok_model
            await first_built.wait()
            return inflight_model

        async def hang_mcp(*_args: object, **_kwargs: object) -> list[object]:
            in_mcp.set()
            await asyncio.get_running_loop().create_future()
            return []

        with (
            patch("ollama_agent.agent.subagents.build_model_from_settings", side_effect=fake_build),
            patch("ollama_agent.agent.subagents.load_subagent_mcp_tools", side_effect=hang_mcp),
        ):
            task = asyncio.create_task(
                build_subagents(sa_list, model_settings=ms, should_interrupt_tool=lambda _: True)
            )
            await in_mcp.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        ok_model.aclose.assert_awaited_once()
        inflight_model.aclose.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
