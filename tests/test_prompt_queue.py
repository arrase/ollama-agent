"""Unit and Pilot tests for prompt queue widget, immediate command classification, and FIFO draining."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import Callable, Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import make_mock_runtime, recording_console
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from rich.text import Text
from textual.containers import ScrollableContainer

from ollama_agent.interfaces.commands.registry import IMMEDIATE_COMMANDS, is_immediate_command
from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.commands import run_slash_command
from ollama_agent.interfaces.tui.completion import slash_completions
from ollama_agent.interfaces.tui.widgets import (
    AgentFooter,
    AgentResponse,
    PromptQueueWidget,
    ReplInput,
    SystemOutputWidget,
    UserMessage,
)
from ollama_agent.streaming.base import StreamingRenderer


def _make_repl_app() -> tuple[OllamaREPL, OllamaAgentApp]:
    repl = OllamaREPL(runtime=make_mock_runtime())
    repl.console = recording_console()
    return repl, OllamaAgentApp(repl)


def _make_stream_recorder(recorded: list[object]) -> Callable[..., object]:
    async def _fake_stream(
        _rt: object,
        prompt: str | Command[object],
        _renderer: object,
        *,
        pinned_skills: Sequence[str] = (),
    ) -> None:
        _ = pinned_skills
        recorded.append(prompt)

    return _fake_stream


class TestPromptQueueWidget(unittest.TestCase):
    """Unit tests for PromptQueueWidget rendering and update behaviors."""

    def test_can_focus_is_false(self) -> None:
        assert not PromptQueueWidget().can_focus

    def test_update_queue_empty_hides_widget(self) -> None:
        widget = PromptQueueWidget()
        widget.update_queue([])
        assert not widget.display

    def test_update_queue_renders_items(self) -> None:
        widget = PromptQueueWidget()
        widget.update_queue(["Prompt alpha", "Prompt beta"])
        assert widget.display
        rendered = str(widget.render())
        assert "Queued (2)" in rendered
        assert "#1 Prompt alpha" in rendered
        assert "#2 Prompt beta" in rendered

    def test_update_queue_truncates_long_items_and_escapes_markup(self) -> None:
        widget = PromptQueueWidget()
        prompt = "[bold red]alert[/bold red] " + "A" * 70
        widget.update_queue([prompt])
        assert widget.display
        rendered = widget.render()
        plain = rendered.plain if isinstance(rendered, Text) else str(rendered)
        assert "..." in plain
        assert "[bold red]alert[/bold red]" in plain

    def test_update_queue_more_than_three_items(self) -> None:
        widget = PromptQueueWidget()
        widget.update_queue([f"Item {i}" for i in range(1, 6)])
        assert widget.display
        rendered = str(widget.render())
        assert "Queued (5)" in rendered
        assert "#1 Item 1" in rendered
        assert "#3 Item 3" in rendered
        assert "#4 Item 4" not in rendered
        assert "+2 more" in rendered


class TestIsImmediateCommand(unittest.TestCase):
    """Unit tests for immediate vs stateful/queued slash command classification."""

    def test_immediate_commands_set(self) -> None:
        assert ("/exit", "*") in IMMEDIATE_COMMANDS
        assert ("/quit", "*") in IMMEDIATE_COMMANDS
        assert ("/queue", "*") in IMMEDIATE_COMMANDS
        assert ("/yolo", "*") in IMMEDIATE_COMMANDS
        assert ("/stealth", "*") not in IMMEDIATE_COMMANDS
        assert ("/model", "list") in IMMEDIATE_COMMANDS
        assert ("/effort", "") in IMMEDIATE_COMMANDS
        assert ("/effort", "list") in IMMEDIATE_COMMANDS
        assert ("/context", "") in IMMEDIATE_COMMANDS
        assert ("/context", "list") in IMMEDIATE_COMMANDS
        assert ("/session", "list") in IMMEDIATE_COMMANDS
        assert ("/session", "delete") not in IMMEDIATE_COMMANDS

    def test_immediate_commands_bypass_queue(self) -> None:
        immediate_samples = [
            "/exit",
            "/quit",
            "/queue",
            "/queue list",
            "/queue clear",
            "/queue rm 1",
            "/queue remove 2",
            "/queue delete 3",
            "/yolo",
            "/yolo on",
            "/yolo off",
            "/model",
            "/model list",
            "/effort",
            "/effort list",
            "/context",
            "/context list",
            "/params",
            "/params list",
            "/session",
            "/session list",
            "/session search memory",
            "/session export sess_123",
            "/task",
            "/task list",
            "/task delete task_abc",
            "/skill",
            "/skill list",
            "/skill show my_skill",
            "/skill delete my_skill",
            "/rag",
            "/rag status",
            "/rag list",
            "/rag create test_db",
            "/rag files",
            "/mcp",
            "/mcp list",
            "/mcp status",
            "/agents",
            "/agents list",
        ]
        for cmd in immediate_samples:
            with self.subTest(cmd=cmd):
                assert is_immediate_command(cmd)

    def test_stateful_commands_and_prompts_are_not_immediate(self) -> None:
        stateful_samples = [
            "Normal prompt message",
            "",
            "/model set qwen2.5-coder:32b",
            "/model llama3:latest",
            "/effort high",
            "/effort set low",
            "/context 8192",
            "/context set 32768",
            "/params set temperature 0.7",
            "/session new",
            "/session resume sess_abc",
            "/session switch sess_abc",
            "/session delete sess_123",
            "/clear",
            "/new",
            "/task create write_unit_tests",
            "/task run task_123",
            "/skill create custom_skill",
            "/rag delete test_db",
            "/rag load test_db",
            "/rag unload",
            "/rag add /path/to/doc.pdf",
            "/rag add /path/to/docs --dir",
            "/rag remove /path/to/doc.pdf",
            "/mcp reload",
            "/stealth",
            "/stealth on",
            "/stealth off",
        ]
        for cmd in stateful_samples:
            with self.subTest(cmd=cmd):
                assert not is_immediate_command(cmd)


class TestPromptQueueFIFO(unittest.IsolatedAsyncioTestCase):
    """Unit tests for FIFO queuing of multiple messages and slash commands."""

    async def test_fifo_queuing_prompts_and_commands(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            inp = app.query_one(ReplInput)
            footer = app.query_one(AgentFooter)
            chat_scroll = app.query_one("#chat-scroll")

            app._is_generating = True

            app.on_repl_input_submitted(ReplInput.Submitted(inp, ""))
            app.on_repl_input_submitted(ReplInput.Submitted(inp, "   \n\t  "))
            assert len(app.prompt_queue) == 0

            app.on_repl_input_submitted(ReplInput.Submitted(inp, "Prompt 1"))
            app.on_repl_input_submitted(ReplInput.Submitted(inp, "/task run task_123"))
            app.on_repl_input_submitted(ReplInput.Submitted(inp, "Prompt 2"))

            assert list(app.prompt_queue) == ["Prompt 1", "/task run task_123", "Prompt 2"]
            assert footer._queued_count == 3
            assert "3 queued" in str(footer.render())
            assert list(chat_scroll.query(".system-message")) == []
            queue_widget = app.query_one(PromptQueueWidget)
            assert queue_widget.display
            assert "Prompt 1" in str(queue_widget.render())
            assert not app.query_one(SystemOutputWidget).display


class TestImmediateCommandExecution(unittest.IsolatedAsyncioTestCase):
    """Unit tests for immediate commands executed while queue is non-empty or generation is active."""

    async def test_immediate_command_bypasses_queue_and_runs_handler(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            app._is_generating = True
            active_worker = MagicMock()
            app._current_worker = active_worker

            with patch("ollama_agent.interfaces.tui.app.run_slash_command", new_callable=AsyncMock) as mock_slash:
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/yolo"))
                await pilot.pause()

                mock_slash.assert_awaited_once_with(app, "/yolo")
                assert len(app.prompt_queue) == 0
                assert app._current_worker is active_worker

    async def test_immediate_command_while_queue_has_items_does_not_drain_queue(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            footer = app.query_one(AgentFooter)
            app._is_generating = True
            app.prompt_queue.extend(["Queued prompt 1", "Queued prompt 2"])
            app.update_queue_ui()

            with patch("ollama_agent.interfaces.tui.app.run_slash_command", new_callable=AsyncMock) as mock_slash:
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/queue list"))
                await pilot.pause()

                mock_slash.assert_awaited_once_with(app, "/queue list")
                assert len(app.prompt_queue) == 2
                assert footer._queued_count == 2

        # Direct run_slash_command on immediate /yolo also does not call process_next_in_queue
        _repl2, app2 = _make_repl_app()
        async with app2.run_test():
            app2.prompt_queue.append("Pending prompt")
            with patch.object(app2, "process_next_in_queue") as mock_drain:
                await run_slash_command(app2, "/yolo")
                mock_drain.assert_not_called()

    async def test_immediate_command_when_idle_sets_current_worker_and_runs(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            with patch("ollama_agent.interfaces.tui.app.run_slash_command", new_callable=AsyncMock) as mock_slash:
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/yolo"))
                assert app._current_worker is not None
                await pilot.pause()
                mock_slash.assert_awaited_once_with(app, "/yolo")


class TestQueueDrainingBehavior(unittest.IsolatedAsyncioTestCase):
    """Unit tests for queue draining when generation or slash commands complete."""

    async def test_process_next_in_queue_noop_when_empty_or_busy(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            with (
                patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream,
                patch("ollama_agent.interfaces.tui.app.run_slash_command", new_callable=AsyncMock) as mock_slash,
            ):
                app.process_next_in_queue()
                mock_stream.assert_not_called()
                mock_slash.assert_not_called()

                app.prompt_queue.append("Pending item")
                app._is_generating = True
                app.process_next_in_queue()
                assert len(app.prompt_queue) == 1

                app._is_generating = False
                app._is_approval_pending = True
                app.process_next_in_queue()
                assert len(app.prompt_queue) == 1
                mock_stream.assert_not_called()

    async def test_drains_prompt_and_slash_items(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            footer = app.query_one(AgentFooter)
            chat_scroll = app.query_one("#chat-scroll")

            app.prompt_queue.append("Drainable prompt")
            app.update_queue_ui()
            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                app.process_next_in_queue()
                await pilot.pause()
                assert len(app.prompt_queue) == 0
                assert footer._queued_count == 0
                assert "queued" not in str(footer.render())
                assert len(list(chat_scroll.query(UserMessage))) == 1
                assert len(list(chat_scroll.query(AgentResponse))) == 1
                mock_stream.assert_called_once()
                assert mock_stream.call_args[0][0] == "Drainable prompt"

            app._is_generating = False
            app.prompt_queue.append("/task run task_123")
            app.update_queue_ui()
            with patch("ollama_agent.interfaces.tui.app.run_slash_command", new_callable=AsyncMock) as mock_slash:
                app.process_next_in_queue()
                await pilot.pause()
                assert len(app.prompt_queue) == 0
                mock_slash.assert_called_once_with(app, "/task run task_123")

    async def test_sequential_queue_draining_flow(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            app.prompt_queue.extend(["Prompt 1", "/session new", "Prompt 2"])
            app.update_queue_ui()
            recorded: list[object] = []

            with patch(
                "ollama_agent.interfaces.tui.app.stream_agent_events",
                side_effect=_make_stream_recorder(recorded),
            ):
                app.process_next_in_queue()
                await pilot.pause()

            assert recorded == ["Prompt 1", "Prompt 2"]
            assert len(app.prompt_queue) == 0


class TestUserCancellationWithQueue(unittest.IsolatedAsyncioTestCase):
    """Unit tests for Esc / Ctrl+C cancellation behavior with the prompt queue."""

    async def test_cancel_generation_clears_queue_and_cancels_worker(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            footer = app.query_one(AgentFooter)
            app.prompt_queue.extend(["Queued prompt 1", "Queued prompt 2"])
            app.update_queue_ui()

            mock_worker = MagicMock(is_running=True)
            app._is_generating = True
            app._current_worker = mock_worker

            app.action_cancel_generation()
            mock_worker.cancel.assert_called_once()
            assert len(app.prompt_queue) == 0
            assert footer._queued_count == 0
            sys_out = app.query_one(SystemOutputWidget)
            assert sys_out.display
            assert "Prompt queue cleared" in str(sys_out.render())

    async def test_action_cancel_or_quit_branches(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            with patch.object(app, "action_cancel_generation") as mock_cancel, patch.object(app, "exit") as mock_exit:
                app._is_generating = True
                app.action_cancel_or_quit()
                mock_cancel.assert_called_once()
                mock_exit.assert_not_called()

                mock_cancel.reset_mock()
                app._is_generating = False
                app._is_approval_pending = True
                app.action_cancel_or_quit()
                mock_cancel.assert_called_once()

                mock_cancel.reset_mock()
                app._is_approval_pending = False
                app.prompt_queue.append("Task")
                app.action_cancel_or_quit()
                mock_cancel.assert_called_once()

                mock_cancel.reset_mock()
                app.prompt_queue.clear()
                app.action_cancel_or_quit()
                mock_cancel.assert_not_called()
                mock_exit.assert_called_once()

    async def test_run_stream_cancelled_error_clears_queue(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            footer = app.query_one(AgentFooter)
            inp = app.query_one(ReplInput)
            app.prompt_queue.append("Stale queued prompt")
            app.update_queue_ui()

            agent_msg = AgentResponse()
            with (
                patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=asyncio.CancelledError()),
                pytest.raises(asyncio.CancelledError),
            ):
                await app.run_stream("Trigger prompt", chat_scroll, agent_msg)

            assert len(app.prompt_queue) == 0
            assert footer._queued_count == 0
            assert not inp.disabled
            assert not app.is_approval_pending
            sys_out = app.query_one(SystemOutputWidget)
            assert sys_out.display
            assert "Execution interrupted by user" in str(sys_out.render())
            assert "Prompt queue cleared" in str(sys_out.render())

    async def test_queue_clear_and_rm_do_not_interrupt_active_generation(self) -> None:
        repl, app = _make_repl_app()
        async with app.run_test():
            mock_worker = MagicMock(is_running=True)
            app._is_generating = True
            app._current_worker = mock_worker
            app.prompt_queue.extend(["Prompt 1", "Prompt 2", "Prompt 3"])
            app.update_queue_ui()

            repl.apply_queue(["rm", "2"])
            assert list(app.prompt_queue) == ["Prompt 1", "Prompt 3"]
            mock_worker.cancel.assert_not_called()
            assert app._is_generating

            repl.apply_queue(["clear"])
            assert len(app.prompt_queue) == 0
            mock_worker.cancel.assert_not_called()
            assert app._is_generating


class TestToolApprovalAndQueue(unittest.IsolatedAsyncioTestCase):
    """Unit tests for HITL approval interaction with prompt queue and input widget."""

    async def test_approval_panel_keeps_input_enabled_and_allows_queuing(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test():
            inp = app.query_one(ReplInput)
            footer = app.query_one(AgentFooter)
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)

            mock_interrupt = MagicMock(value={"action_requests": [{"name": "read_file", "args": {"path": "main.py"}}]})

            async def fake_stream(
                rt: object, _prompt: object, renderer: StreamingRenderer, *, pinned_skills: Sequence[str] = ()
            ) -> None:
                _ = pinned_skills
                await renderer.handle_interrupt({"interrupts": [mock_interrupt]}, rt)  # type: ignore[arg-type]

            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=fake_stream):
                await app.run_stream("Read file prompt", chat_scroll, agent_msg)

            assert app.is_approval_pending
            assert not inp.disabled
            assert "Approval required" in str(footer.render())

            app.on_repl_input_submitted(ReplInput.Submitted(inp, "Prompt during approval"))
            assert list(app.prompt_queue) == ["Prompt during approval"]
            assert footer._queued_count == 1
            assert "1 queued" in str(footer.render())

    async def test_approval_decision_resumes_stream_and_drains_queue(self) -> None:
        _repl, app = _make_repl_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)

            app._is_approval_pending = True
            app.prompt_queue.append("Subsequent queued prompt")
            app.update_queue_ui()

            processed: list[object] = []
            resume_map = {"intr-1": {"decisions": [{"type": "approve"}]}}
            with patch(
                "ollama_agent.interfaces.tui.app.stream_agent_events",
                side_effect=_make_stream_recorder(processed),
            ):
                await app._handle_approval_decision(resume_map, chat_scroll, agent_msg)
                await pilot.pause()

            assert not app.is_approval_pending
            assert len(processed) == 2
            assert isinstance(processed[0], Command)
            assert processed[0].resume == resume_map
            assert processed[1] == "Subsequent queued prompt"
            assert len(app.prompt_queue) == 0


class TestQueueSlashCommandsHandler(unittest.TestCase):
    """Synchronous unit tests for /queue subcommands and queue autocomplete (no app boot needed)."""

    def test_queue_list_clear_and_errors(self) -> None:
        repl, app = _make_repl_app()
        empty_msg = repl.apply_queue([])
        assert "Prompt queue is empty" in empty_msg
        usage_msg = repl.apply_queue(["rm"])
        assert "Usage: /queue rm <position>" in usage_msg
        empty_rm_msg = repl.apply_queue(["rm", "1"])
        assert "Prompt queue is empty." in empty_rm_msg
        unknown_msg = repl.apply_queue(["unknown_cmd"])
        assert "Unknown queue subcommand 'unknown_cmd'" in unknown_msg

        app.prompt_queue.extend(["Prompt alpha", "Prompt beta"])
        listed = repl.apply_queue(["list"])
        assert "Queued prompts (2)" in listed
        assert "#1" in listed
        assert "Prompt alpha" in listed
        assert "#2" in listed
        assert "Prompt beta" in listed

        cleared = repl.apply_queue(["clear"])
        assert "Prompt queue cleared (2 removed)" in cleared
        assert len(app.prompt_queue) == 0

        # Subcommands are case-insensitive while unknown subcommands preserve original casing
        app.prompt_queue.extend(["Alpha", "Beta"])
        listed_upper = repl.apply_queue(["LIST"])
        assert "Queued prompts (2)" in listed_upper
        removed_upper = repl.apply_queue(["RM", "1"])
        assert "Removed #1" in removed_upper
        cleared_upper = repl.apply_queue(["CLEAR"])
        assert "Prompt queue cleared (1 removed)" in cleared_upper
        bogus_msg = repl.apply_queue(["BoGuS"])
        assert "'BoGuS'" in bogus_msg

    def test_queue_rm_aliases_hash_and_validation(self) -> None:
        repl, app = _make_repl_app()
        app.prompt_queue.extend(["Item 1", "Item 2", "Item 3"])

        removed_second = repl.apply_queue(["rm", "2"])
        assert "Removed #2 from prompt queue: Item 2" in removed_second
        assert list(app.prompt_queue) == ["Item 1", "Item 3"]

        removed_first = repl.apply_queue(["rm", "#1"])
        assert "Removed #1 from prompt queue: Item 1" in removed_first
        assert list(app.prompt_queue) == ["Item 3"]

        invalid_pos = repl.apply_queue(["rm", "abc"])
        assert "Invalid queue position 'abc'" in invalid_pos
        zero_pos = repl.apply_queue(["rm", "0"])
        assert "Queue position 0 out of range (queue has 1 items)." in zero_pos
        high_pos = repl.apply_queue(["rm", "5"])
        assert "Queue position 5 out of range (queue has 1 items)." in high_pos

        app.prompt_queue.append("Item 4")
        removed_alias = repl.apply_queue(["remove", "1"])
        assert "Removed #1 from prompt queue: Item 3" in removed_alias
        deleted_alias = repl.apply_queue(["delete", "1"])
        assert "Removed #1 from prompt queue: Item 4" in deleted_alias
        assert len(app.prompt_queue) == 0

    def test_queue_rm_autocomplete(self) -> None:
        repl, app = _make_repl_app()
        app.prompt_queue.extend(["First queued prompt", "Second queued prompt"])

        comps = slash_completions("/queue rm ", repl, list(app.prompt_queue))
        assert [c for c, _ in comps] == ["/queue rm 1", "/queue rm 2"]
        assert "#1" in comps[0][1].plain
        assert "First queued prompt" in comps[0][1].plain

        comps_filtered = slash_completions("/queue remove 2", repl, list(app.prompt_queue))
        assert [c for c, _ in comps_filtered] == ["/queue remove 2"]

        comps_hash = slash_completions("/queue delete #1", repl, list(app.prompt_queue))
        assert [c for c, _ in comps_hash] == ["/queue delete 1"]


class TestSessionTransitionsWithQueue(unittest.IsolatedAsyncioTestCase):
    """Unit tests for session creation, switching, and resuming with queued items."""

    async def test_session_new_clear_and_new_aliases_drain_subsequent_queue(self) -> None:
        for cmd in ("/session new", "/clear", "/new"):
            with self.subTest(cmd=cmd):
                repl, app = _make_repl_app()
                async with app.run_test() as pilot:
                    app.prompt_queue.extend([cmd, "First message in fresh session"])
                    recorded: list[object] = []
                    with (
                        patch("ollama_agent.interfaces.tui.repl.new_session", return_value="sess_new_999"),
                        patch(
                            "ollama_agent.interfaces.tui.app.stream_agent_events",
                            side_effect=_make_stream_recorder(recorded),
                        ),
                    ):
                        app.process_next_in_queue()
                        await pilot.pause()

                    assert repl.runtime.thread_id == "sess_new_999"
                    assert len(app.prompt_queue) == 0
                    assert recorded == ["First message in fresh session"]

    async def test_session_resume_success_and_not_found_drain_subsequent_queue(self) -> None:
        repl, app = _make_repl_app()
        repl.runtime.get_thread_messages = AsyncMock(
            return_value=[HumanMessage(content="Hello prev"), AIMessage(content="Hi there")]
        )
        repl.runtime.count_effective_tokens = AsyncMock(return_value=128)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            app.prompt_queue.extend(["/session resume sess_target_123", "Followup question"])
            recorded: list[object] = []

            with (
                patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess_target_123"),
                patch(
                    "ollama_agent.interfaces.tui.app.stream_agent_events",
                    side_effect=_make_stream_recorder(recorded),
                ),
            ):
                app.process_next_in_queue()
                await pilot.pause()

            assert repl.runtime.thread_id == "sess_target_123"
            assert repl.runtime.last_context_tokens == 128
            assert len(list(chat_scroll.query(UserMessage))) == 2
            assert len(list(chat_scroll.query(AgentResponse))) == 2
            assert recorded == ["Followup question"]

            # Resume not found still drains subsequent prompt cleanly
            app.prompt_queue.extend(["/session resume nonexistent_id", "Subsequent message"])
            recorded2: list[object] = []

            def fake_resume_not_found(console: object, target_id: str) -> None:
                console.print(f"[red]Session '{target_id}' not found.[/red]")  # type: ignore[attr-defined]

            with (
                patch("ollama_agent.interfaces.tui.commands.resume_session", side_effect=fake_resume_not_found),
                patch(
                    "ollama_agent.interfaces.tui.app.stream_agent_events",
                    side_effect=_make_stream_recorder(recorded2),
                ),
            ):
                app.process_next_in_queue()
                await pilot.pause()

            assert list(chat_scroll.query(".system-message")) == []
            assert len(app.prompt_queue) == 0
            assert recorded2 == ["Subsequent message"]
