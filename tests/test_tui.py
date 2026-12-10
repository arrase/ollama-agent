from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import make_mock_repl, make_mock_runtime
from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console
from textual import events
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.widgets import Button, Collapsible, Input, Markdown, OptionList, Static, TextArea

from ollama_agent.agent.episodic_memory import HistoryError
from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.commands import run_slash_command
from ollama_agent.interfaces.tui.completion import (
    _get_cached_models,
    _list_models_sync,
    _model_cache,
    file_completions,
    slash_completions,
)
from ollama_agent.interfaces.tui.renderer import _TUIStreamingRenderer
from ollama_agent.interfaces.tui.screens import MainScreen
from ollama_agent.interfaces.tui.widgets import (
    AgentFooter,
    AgentHeader,
    AgentResponse,
    ApprovalPanel,
    PromptQueueWidget,
    ReplInput,
    SystemOutputWidget,
    UserMessage,
    WelcomeBanner,
)
from ollama_agent.interfaces.tui.widgets.messages import (
    _SPINNER_FRAMES,
    ApprovalOutcomeMessage,
    ToolCallMessage,
)
from ollama_agent.interfaces.tui.widgets.welcome import _format_cwd
from ollama_agent.settings.config import HITLSettings, Settings
from ollama_agent.streaming import InterruptGroup, PendingAction
from ollama_agent.tasks.commands import apply_task_settings
from ollama_agent.tasks.manager import Task


class TestTUIComponents(unittest.IsolatedAsyncioTestCase):
    """Unit tests for modern minimalist TUI components and widgets."""

    def setUp(self) -> None:
        self.repl_mock = make_mock_repl()
        self.repl_mock.runtime.settings.model.name = "qwen2.5-coder:32b"
        self.repl_mock.runtime.settings.model.reasoning_effort = "high"
        self.repl_mock.runtime.settings.runtime.collapse_thinking = True
        self.repl_mock.runtime.yolo_mode = False
        self.repl_mock.runtime.stealth_mode = False
        self.repl_mock._rag_ctx = None

    def test_agent_header_format_default(self) -> None:
        self.repl_mock.runtime.settings.model.context_window = 16384
        self.repl_mock.runtime.last_context_tokens = 2048
        header = AgentHeader(self.repl_mock)
        header.update_header()
        rendered = header.render()
        assert "ollama-agent" in str(rendered)
        assert "qwen2.5-coder:32b" in str(rendered)
        assert "high" in str(rendered)
        assert "Context:" in str(rendered)
        assert "2.0k/16.4k" in str(rendered)
        assert "YOLO: ON" not in str(rendered)
        assert "STEALTH: ON" not in str(rendered)

    def test_agent_header_format_zero_tokens(self) -> None:
        self.repl_mock.runtime.settings.model.context_window = 16384
        self.repl_mock.runtime.last_context_tokens = 0
        header = AgentHeader(self.repl_mock)
        header.update_header()
        rendered = header.render()
        assert "Context:" in str(rendered)
        assert "0/16.4k (0%)" in str(rendered)

    def test_agent_header_format_yolo_and_rag(self) -> None:
        self.repl_mock.runtime.settings.model.context_window = 8192
        self.repl_mock.runtime.last_context_tokens = 7500
        self.repl_mock.runtime.yolo_mode = True
        rag_ctx_mock = MagicMock()
        rag_ctx_mock.rag_manager.current_database = "docs_db"
        self.repl_mock._rag_ctx = rag_ctx_mock

        header = AgentHeader(self.repl_mock)
        header.update_header()
        rendered = header.render()
        assert "YOLO" in str(rendered)
        assert "docs_db" in str(rendered)
        assert "Context:" in str(rendered)

    def test_agent_footer_idle_and_generating(self) -> None:
        footer = AgentFooter()
        footer.update_footer()
        idle_text = str(footer.render())
        assert "interrupt" in idle_text
        assert "commands" in idle_text

        footer.set_generating(True)
        gen_text = str(footer.render())
        assert "Generating response" in gen_text

        footer.set_approval(True)
        appr_text = str(footer.render())
        assert "Approval required" in appr_text
        assert "approve" in appr_text
        assert "edit" in appr_text
        assert "reject" in appr_text
        assert "reason" in appr_text
        assert "respond" not in appr_text

        footer.set_approval(True, mode="menu", allowed=("approve", "reject"))
        restricted_text = str(footer.render())
        assert "approve" in restricted_text
        assert "reject" in restricted_text
        assert "edit" not in restricted_text

        footer.set_approval(True, mode="menu", allowed=("approve", "reject", "respond"))
        mixed_text = str(footer.render())
        assert "respond" in mixed_text

        footer.set_approval(True, mode="input")
        input_text = str(footer.render())
        assert "Input required" in input_text
        assert "confirm" in input_text
        assert "back" in input_text

        footer.set_approval(True, mode="editor")
        editor_text = str(footer.render())
        assert "Edit arguments" in editor_text
        assert "^s" in editor_text
        assert "save" in editor_text
        assert "back" in editor_text

        footer.set_approval(True, mode="question")
        q_text = str(footer.render())
        assert "Input required" in q_text
        assert "send" in q_text
        assert "cancel" in q_text

        footer.set_approval(False)
        footer.set_generating(False)
        assert "interrupt" in str(footer.render())

    def test_agent_footer_with_queue(self) -> None:
        footer = AgentFooter()
        footer.set_queued_count(3)
        assert "3 queued" in str(footer.render())

        footer.set_generating(True)
        assert "3 queued" in str(footer.render())

        footer.set_approval(True)
        assert "3 queued" in str(footer.render())

        footer.set_queued_count(0)
        assert "queued" not in str(footer.render())

    def test_user_message_compose(self) -> None:
        msg = UserMessage("How do I build a minimal CLI?")
        composed = list(msg.compose())
        assert len(composed) == 2
        assert "you" in str(composed[0].render())
        assert str(composed[1].render()) == "How do I build a minimal CLI?"

    @staticmethod
    def _make_response_app() -> App[None]:
        class _ResponseApp(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.repl = MagicMock()
                self.repl.runtime.settings.runtime.collapse_thinking = True

            def compose(self) -> ComposeResult:
                yield AgentResponse()

        return _ResponseApp()

    def test_tool_call_and_output_messages(self) -> None:
        tc = ToolCallMessage("read_file", agent_name="researcher", summary="README.md")
        running = str(tc.render())
        assert "read_file" in running
        assert "[researcher]" in running
        assert "README.md" in running

        tc.complete(output_len=256, duration_ms=120)
        completed = str(tc.render())
        assert "✓" in completed
        assert "read_file" in completed
        assert "[researcher]" in completed
        assert "256 chars" in completed
        assert "120ms" in completed

    async def test_agent_response_workflow(self) -> None:
        app = self._make_response_app()
        async with app.run_test():
            agent_msg = app.query_one(AgentResponse)
            assert agent_msg is not None

            # Test appending thinking
            agent_msg.append_thinking("Thinking step 1...")
            agent_msg.append_thinking(" step 2...")
            assert agent_msg.current_thinking is not None
            agent_msg._animate_thinking()
            assert "Thinking" in agent_msg.current_thinking.title

            # Test appending text (stops thinking animation and flushes)
            agent_msg.append_text("# Heading\nHello world")
            agent_msg.flush_text()
            assert agent_msg.current_text_widget is not None

            # Unified ToolCallMessage updated in place on completion
            agent_msg.add_tool_call("web_search", summary="textual", call_id="c1")
            agent_msg.complete_tool_call(output_len=120, call_id="c1", duration_ms=45)
            agent_msg.add_error("Network timeout")
            agent_msg.add_warning("High latency")
            agent_msg.finish_generation()

            # Verify mounted widgets
            tool_calls = list(agent_msg.query(ToolCallMessage))
            assert len(tool_calls) == 1
            rendered_tool = str(tool_calls[0].render())
            assert "✓" in rendered_tool
            assert "web_search" in rendered_tool
            assert "textual" in rendered_tool
            assert "120 chars" in rendered_tool
            assert "45ms" in rendered_tool
            sys_msgs = agent_msg.query(".system-message")
            assert len(sys_msgs) == 2

    async def test_tool_call_message_live_lifecycle_and_error_state(self) -> None:
        app = self._make_response_app()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)

            # Starts running with spinner timer mounted, agent badge, tool name, and arg summary
            fast = agent_msg.add_tool_call("read_file", agent="researcher", summary="app.py", call_id="c-fast")
            await pilot.pause()
            assert fast._status == "running"
            assert fast._spinner_timer is not None
            running_text = str(fast.render())
            assert _SPINNER_FRAMES[fast._frame] in running_text
            assert "[researcher]" in running_text
            assert "read_file" in running_text
            assert "app.py" in running_text

            # Complete with ms duration stops timer and updates in place with ✓
            fast.complete(output_len=128, duration_ms=42, is_error=False)
            assert fast._status == "ok"
            assert fast._spinner_timer is None
            done_fast = str(fast.render())
            assert "✓" in done_fast
            assert "128 chars" in done_fast
            assert "42ms" in done_fast

            # Complete with >= 1s duration formats as seconds (1.5s)
            slow = agent_msg.add_tool_call("execute", summary="pytest", call_id="c-slow")
            await pilot.pause()
            slow.complete(output_len=512, duration_ms=1500, is_error=False)
            assert slow._spinner_timer is None
            done_slow = str(slow.render())
            assert "✓" in done_slow
            assert "512 chars" in done_slow
            assert "1.5s" in done_slow

            # Complete with is_error=True shows ✗ error state
            failed = agent_msg.add_tool_call("execute", summary="false", call_id="c-err")
            await pilot.pause()
            failed.complete(output_len=19, duration_ms=12, is_error=True)
            assert failed._status == "error"
            assert failed._spinner_timer is None
            done_err = str(failed.render())
            assert "✗" in done_err
            assert "19 chars" in done_err
            assert "12ms" in done_err

    async def test_tool_call_parallel_matching_orphan_and_finish_generation(self) -> None:
        app = self._make_response_app()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)

            # Parallel calls: inner subagent call finishes while outer task call stays running
            outer = agent_msg.add_tool_call("task", summary="audit codebase", call_id="outer-1")
            inner = agent_msg.add_tool_call("read_file", agent="auditor", summary="main.py", call_id="inner-1")
            await pilot.pause()

            completed = agent_msg.complete_tool_call(
                output_len=320,
                agent="auditor",
                name="read_file",
                call_id="inner-1",
                duration_ms=42,
            )
            assert completed is inner
            assert inner._status == "ok"
            assert inner._spinner_timer is None
            assert "✓" in str(inner.render())
            assert "320 chars" in str(inner.render())
            assert "42ms" in str(inner.render())
            assert outer._status == "running"
            assert outer._spinner_timer is not None

            # finish_generation() stops lingering spinner timers on unfinished calls
            agent_msg.finish_generation()
            assert outer._spinner_timer is None
            assert agent_msg._active_tools == []

            # Orphan complete_tool_call mounts a completed ToolCallMessage cleanly without a running timer
            orphan = agent_msg.complete_tool_call(
                output_len=88,
                agent="helper",
                name="grep",
                call_id="orphan-1",
                duration_ms=1500,
            )
            await pilot.pause()
            assert orphan in list(agent_msg.query(ToolCallMessage))
            assert orphan._status == "ok"
            assert orphan._spinner_timer is None
            orphan_text = str(orphan.render())
            assert "✓" in orphan_text
            assert "[helper]" in orphan_text
            assert "grep" in orphan_text
            assert "88 chars" in orphan_text
            assert "1.5s" in orphan_text

    async def test_approval_outcome_merges_into_tool_call_for_approved_allowed_edited(self) -> None:
        app = self._make_response_app()
        cases: list[tuple[str, str, str, str | None]] = [
            ("approved", "Approved", "execute", "worker"),
            ("allowed", "Allowed for session & approved", "write_file", None),
            ("edited", "Edited", "execute", None),
        ]
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            for variant, label, tool_name, agent_name in cases:
                outcome = agent_msg.add_approval_outcome(
                    f"{tool_name} — {label}",
                    variant=variant,
                    tool_name=tool_name,
                    agent_name=agent_name,
                    arg_summary="ls -la",
                    outcome_label=label,
                )
                await pilot.pause()
                assert outcome.mergeable
                assert outcome in list(agent_msg.query(ApprovalOutcomeMessage))

                tc = agent_msg.add_tool_call(tool_name, agent=agent_name, summary="ls -la", call_id=f"c-{variant}")
                await pilot.pause()

                assert list(agent_msg.query(ApprovalOutcomeMessage)) == []
                assert tc.approval_variant == variant
                running = str(tc.render())
                assert tool_name in running
                assert label in running

                agent_msg.complete_tool_call(output_len=64, agent=agent_name, name=tool_name, call_id=f"c-{variant}")
                completed = str(tc.render())
                assert "✓" in completed
                assert label in completed
                assert "64 chars" in completed

    async def test_approval_outcome_rejected_and_cancelled_stay_mounted_with_args(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            # Rejecting keeps ApprovalOutcomeMessage mounted with arg_summary and does not merge
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock):
                panel.start(
                    self._single_group(name="execute", args={"command": "rm -rf /tmp/demo"}, agent_name="worker"),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("n")
                await pilot.pause()

            agent_msg.add_tool_call("execute", agent="worker", summary="echo ok", call_id="c-after-reject")
            await pilot.pause()
            outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
            assert len(outcomes) == 1
            assert not outcomes[0].mergeable
            rejected_text = str(outcomes[0].render())
            assert "✗" in rejected_text
            assert "[worker]" in rejected_text
            assert "execute" in rejected_text
            assert "rm -rf /tmp/demo" in rejected_text
            assert "Rejected" in rejected_text

            # Cancelling keeps ApprovalOutcomeMessage mounted with arg_summary
            with patch.object(app, "cancel_approval", new_callable=AsyncMock):
                panel.start(
                    self._single_group(name="write_file", args={"file_path": "/etc/demo.conf", "content": "x"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("c")
                await pilot.pause()

            outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
            assert len(outcomes) == 2
            assert not outcomes[1].mergeable
            cancelled_text = str(outcomes[1].render())
            assert "✗" in cancelled_text
            assert "write_file" in cancelled_text
            assert "/etc/demo.conf" in cancelled_text
            assert "Cancelled" in cancelled_text

    async def test_thinking_elapsed_duration_and_after_activity_spacing(self) -> None:
        # Plain text without prior activity has no after-activity class
        plain_app = self._make_response_app()
        async with plain_app.run_test():
            plain_msg = plain_app.query_one(AgentResponse)
            plain_msg.append_text("Direct answer")
            plain_msg.flush_text()
            assert isinstance(plain_msg.current_text_widget, Markdown)
            assert not plain_msg.current_text_widget.has_class("after-activity")

        # Thinking >= 0.1s removes thinking-active, appends duration, and marks subsequent Markdown after-activity
        clock = [100.0]
        app = self._make_response_app()
        with patch("ollama_agent.interfaces.tui.widgets.messages.time.monotonic", side_effect=lambda: clock[0]):
            async with app.run_test():
                agent_msg = app.query_one(AgentResponse)
                agent_msg.append_thinking("Analyzing request")
                thinking = agent_msg.current_thinking
                assert isinstance(thinking, Collapsible)
                assert thinking.has_class("thinking-active")

                clock[0] = 101.4
                agent_msg.append_text("Final answer")
                agent_msg.flush_text()

                assert not thinking.has_class("thinking-active")
                assert thinking.title == "Thought process · 1.4s"
                assert isinstance(agent_msg.current_text_widget, Markdown)
                assert agent_msg.current_text_widget.has_class("after-activity")

                # Thinking < 0.1s omits elapsed duration
                clock[0] = 200.0
                agent_msg.append_thinking("Quick check")
                brief = agent_msg.current_thinking
                assert isinstance(brief, Collapsible)
                assert brief.has_class("thinking-active")
                clock[0] = 200.05
                agent_msg.finish_generation()
                assert not brief.has_class("thinking-active")
                assert brief.title == "Thought process"

    def test_system_output_widget_lifecycle(self) -> None:
        widget = SystemOutputWidget()
        assert not widget.display

        # Show notice
        widget.show_notice("🛑 Prompt queue cleared.")
        assert widget.display
        assert "Prompt queue cleared" in str(widget.render())

        # Show output with title
        widget.show_output("Model table content", title="/model list")
        assert widget.display
        rendered = str(widget.render())
        assert "/model list" in rendered
        assert "Model table content" in rendered

        # Clear output
        widget.clear_output()
        assert not widget.display

    async def test_repl_input_history_and_keys(self) -> None:
        inp = ReplInput()
        inp.add_history_entry("first message")
        inp.add_history_entry("second message")
        inp.add_history_entry("second message")  # duplicate should not append

        assert len(inp._history) == 2
        assert inp._history[-1] == "second message"

        # Test history navigation keys
        up_event = events.Key("up", "up")
        handled_up = inp._handle_history_key(up_event)
        assert handled_up
        assert inp.text == "second message"

        handled_up2 = inp._handle_history_key(up_event)
        assert handled_up2
        assert inp.text == "first message"

        down_event = events.Key("down", "down")
        handled_down = inp._handle_history_key(down_event)
        assert handled_down
        assert inp.text == "second message"

    async def test_repl_input_multiline_and_keys(self) -> None:
        class InputApp(App):
            def compose(self) -> ComposeResult:
                yield OptionList(id="autocomplete-list")
                yield ReplInput(id="repl-input")

            def on_mount(self) -> None:
                self.query_one("#autocomplete-list", OptionList).display = False

        app = InputApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test() as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.add_history_entry("prev command")

                # 1. Height adjusts on multiline text
                inp.text = "line 1\nline 2\nline 3"
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 3

                # 2. Text reset resets height to default minimum (1)
                inp.text = ""
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 1

                # 3. Backslash continuation (\ + Enter) inserts newline
                inp.text = "SELECT * FROM test \\"
                inp.action_cursor_line_end()
                inp.on_key(events.Key("enter", "\r"))
                await pilot.pause()
                assert inp.text == "SELECT * FROM test \n"
                assert inp.styles.height is not None
                assert inp.styles.height.value == 2

                # 4. Multiline navigation vs history
                inp.text = "first line\nsecond line"
                await pilot.pause()
                inp.cursor_location = (1, 0)
                # Up on second line should NOT trigger history
                assert not inp._handle_history_key(events.Key("up", "up"))

                # Up on first line but col > 0 should move cursor to (0, 0)
                inp.cursor_location = (0, 5)
                assert inp._handle_history_key(events.Key("up", "up"))
                assert inp.cursor_location == (0, 0)

                # Up on (0, 0) should trigger history
                assert inp._handle_history_key(events.Key("up", "up"))
                assert inp.text == "prev command"

    @staticmethod
    def _make_approval_app() -> tuple[OllamaAgentApp, MagicMock]:
        repl_mock = make_mock_repl()
        app = OllamaAgentApp(repl_mock)
        return app, repl_mock

    @staticmethod
    def _single_group(
        *,
        interrupt_id: str = "intr-1",
        name: str = "execute",
        args: dict[str, object] | None = None,
        allowed: tuple[str, ...] = ("approve", "edit", "reject"),
        agent_name: str | None = None,
    ) -> list[InterruptGroup]:
        return [
            InterruptGroup(
                interrupt_id=interrupt_id,
                actions=(
                    PendingAction(
                        name=name,
                        args=dict(args) if args is not None else {"command": "ls"},
                        allowed_decisions=allowed,
                        agent_name=agent_name,
                    ),
                ),
            )
        ]

    async def test_approval_panel_option_list_navigation_and_enter(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(self._single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                opts = panel.query_one("#approval-options", OptionList)
                assert panel.display
                assert app.focused is opts
                assert opts.highlighted == 0

                # Move down with arrow key and 'j', then up with 'k' -> index 2 ('reject')
                await pilot.press("down")
                assert opts.highlighted == 1
                await pilot.press("j")
                assert opts.highlighted == 2
                await pilot.press("j")
                assert opts.highlighted == 3
                await pilot.press("k")
                assert opts.highlighted == 2
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                resume_map = mock_handle.call_args.args[0]
                assert resume_map == {"intr-1": {"decisions": [{"type": "reject"}]}}
                assert not panel.display
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "Rejected" in str(outcomes[0].render())

    async def test_approval_panel_direct_shortcuts_letters_and_digits(self) -> None:
        cases: list[tuple[str, dict[str, object], bool]] = [
            ("y", {"intr-1": {"decisions": [{"type": "approve"}]}}, False),
            ("1", {"intr-1": {"decisions": [{"type": "approve"}]}}, False),
            ("n", {"intr-1": {"decisions": [{"type": "reject"}]}}, False),
            ("3", {"intr-1": {"decisions": [{"type": "reject"}]}}, False),
            ("a", {"intr-1": {"decisions": [{"type": "approve"}]}}, True),
            ("5", {"intr-1": {"decisions": [{"type": "approve"}]}}, True),
        ]
        for key, expected_resume, expected_auto in cases:
            with self.subTest(key=key):
                app, repl = self._make_approval_app()
                async with app.run_test() as pilot:
                    chat_scroll = app.query_one("#chat-scroll")
                    agent_msg = AgentResponse()
                    await chat_scroll.mount(agent_msg)
                    panel = app.query_one(ApprovalPanel)

                    with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                        panel.start(self._single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                        await pilot.pause()
                        await pilot.press(key)
                        await pilot.pause()

                        mock_handle.assert_awaited_once()
                        assert mock_handle.call_args.args[0] == expected_resume
                        assert ("execute" in repl.runtime.auto_approved_tools) == expected_auto

        # Cancel shortcuts 'c' and '6'
        for cancel_key in ("c", "6"):
            with self.subTest(cancel_key=cancel_key):
                app, _repl = self._make_approval_app()
                async with app.run_test() as pilot:
                    chat_scroll = app.query_one("#chat-scroll")
                    agent_msg = AgentResponse()
                    await chat_scroll.mount(agent_msg)
                    panel = app.query_one(ApprovalPanel)

                    with (
                        patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle,
                        patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel,
                    ):
                        panel.start(self._single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                        await pilot.pause()
                        await pilot.press(cancel_key)
                        await pilot.pause()

                        mock_handle.assert_not_awaited()
                        mock_cancel.assert_awaited_once()
                        assert not panel.display

    async def test_approval_panel_reject_with_reason_and_back_escape(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(self._single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                # Press 'r' -> opens reject reason input; Esc goes back to menu
                await pilot.press("r")
                await pilot.pause()
                assert panel._view == "reject_reason"
                assert "Input required" in str(footer.render())

                await pilot.press("escape")
                await pilot.pause()
                assert panel._view == "menu"
                assert panel.display

                # Press '4' -> opens reject reason input again and submits custom reason
                await pilot.press("4")
                await pilot.pause()
                inp = panel.query_one("#approval-input", Input)
                assert app.focused is inp
                inp.value = "use /tmp instead"
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {"decisions": [{"type": "reject", "message": "use /tmp instead"}]}
                }
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "use /tmp instead" in str(outcomes[0].render())

    async def test_approval_panel_edit_execute_command(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    self._single_group(name="execute", args={"command": "rm -rf ./build"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("e")
                await pilot.pause()

                assert panel._view == "edit_command"
                inp = panel.query_one("#approval-input", Input)
                assert inp.value == "rm -rf ./build"

                # Empty command shows inline error and keeps panel open
                inp.value = "   "
                await pilot.press("enter")
                await pilot.pause()
                err = panel.query_one("#approval-error", Static)
                assert err.display
                assert "empty" in str(err.render()).lower()
                mock_handle.assert_not_awaited()

                # Valid edited command submits edit decision
                inp.value = "ls -la ./build"
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {
                        "decisions": [
                            {
                                "type": "edit",
                                "edited_action": {"name": "execute", "args": {"command": "ls -la ./build"}},
                            }
                        ]
                    }
                }
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "Edited" in str(outcomes[0].render())

    async def test_approval_panel_edit_json_validation_back_and_save(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    self._single_group(name="write_file", args={"file_path": "/a.txt", "content": "old"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("2")
                await pilot.pause()

                assert panel._view == "edit_json"
                editor = panel.query_one("#approval-editor", TextArea)
                assert json.loads(editor.text) == {"file_path": "/a.txt", "content": "old"}

                # Invalid JSON displays inline error
                editor.text = "{broken"
                await pilot.press("ctrl+s")
                await pilot.pause()
                err = panel.query_one("#approval-error", Static)
                assert err.display
                assert "Invalid JSON" in str(err.render())

                # Non-object JSON displays inline error
                editor.text = '["not", "dict"]'
                panel.on_button_pressed(Button.Pressed(panel.query_one("#approval-save-btn", Button)))
                await pilot.pause()
                assert err.display
                assert "JSON object" in str(err.render())

                # Back button returns to menu
                panel.on_button_pressed(Button.Pressed(panel.query_one("#approval-back-btn", Button)))
                await pilot.pause()
                assert panel._view == "menu"

                # Re-open and save valid JSON via Ctrl+S
                await pilot.press("e")
                await pilot.pause()
                editor.text = json.dumps({"file_path": "/b.txt", "content": "updated"})
                await pilot.press("ctrl+s")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {
                        "decisions": [
                            {
                                "type": "edit",
                                "edited_action": {
                                    "name": "write_file",
                                    "args": {"file_path": "/b.txt", "content": "updated"},
                                },
                            }
                        ]
                    }
                }

    async def test_approval_panel_respond_mode_for_ask_user(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    self._single_group(
                        name="ask_user",
                        args={"question": "Deploy to staging?"},
                        allowed=("respond",),
                        agent_name="deployer",
                    ),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()

                assert panel._view == "respond"
                assert panel.has_class("question-mode")
                assert "Input required" in str(footer.render())
                assert "[deployer]" in str(panel.query_one("#approval-header", Static).render())
                assert "Deploy to staging?" in str(panel.query_one("#approval-details", Static).render())

                # Empty submission shows error
                inp = panel.query_one("#approval-input", Input)
                inp.value = "   "
                await pilot.press("enter")
                await pilot.pause()
                assert panel.query_one("#approval-error", Static).display
                mock_handle.assert_not_awaited()

                # Valid answer submits respond decision
                inp.value = "staging"
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {"decisions": [{"type": "respond", "message": "staging"}]}
                }
                assert not panel.has_class("question-mode")
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                outcome_text = str(outcomes[0].render())
                assert "[deployer]" in outcome_text
                assert "Deploy to staging?" in outcome_text
                assert "↳" in outcome_text
                assert "staging" in outcome_text

    async def test_approval_panel_custom_payload_none_and_escape_cancel(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            groups = [InterruptGroup(interrupt_id="custom-9", custom_payload={"confirm": "migrate"}, is_custom=True)]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                assert panel._view == "custom"
                assert panel.has_class("question-mode")
                assert "migrate" in str(panel.query_one("#approval-details", Static).render())

                inp = panel.query_one("#approval-input", Input)
                inp.value = '{"ok": true}'
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {"custom-9": {"ok": True}}

            # interrupt(None) with is_custom=True still prompts in ApprovalPanel
            none_groups = [InterruptGroup(interrupt_id="custom-none", custom_payload=None, is_custom=True)]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(none_groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                assert panel.display
                assert panel._view == "custom"
                inp = panel.query_one("#approval-input", Input)
                inp.value = "acknowledged"
                await pilot.press("enter")
                await pilot.pause()
                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {"custom-none": "acknowledged"}

            # Pressing Escape in custom view cancels directly
            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                assert not panel.display

    async def test_approval_panel_sequential_multi_action_and_subagent_badge(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            groups = [
                InterruptGroup(
                    interrupt_id="intr-a",
                    actions=(
                        PendingAction(
                            name="execute",
                            args={"command": "echo hi"},
                            allowed_decisions=("approve", "edit", "reject"),
                            agent_name="worker",
                        ),
                    ),
                ),
                InterruptGroup(
                    interrupt_id="intr-b",
                    actions=(
                        PendingAction(
                            name="delete",
                            args={"file_path": "/old.log"},
                            allowed_decisions=("approve", "reject"),
                        ),
                    ),
                ),
            ]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                header = panel.query_one("#approval-header", Static)
                assert "(1/2)" in str(header.render())
                assert "[worker]" in str(header.render())

                # Step 1: approve
                await pilot.press("y")
                await pilot.pause()
                mock_handle.assert_not_awaited()
                assert panel.display
                assert "(2/2)" in str(header.render())
                assert "delete" in str(header.render())

                # Step 2: reject
                await pilot.press("n")
                await pilot.pause()
                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-a": {"decisions": [{"type": "approve"}]},
                    "intr-b": {"decisions": [{"type": "reject"}]},
                }
                assert not panel.display

                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 2
                assert "[worker] execute" in str(outcomes[0].render())
                assert "delete" in str(outcomes[1].render())

    async def test_approval_panel_ignores_shortcuts_while_typing_in_input(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            repl_input = app.query_one(ReplInput)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(self._single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                # Focus the REPL TextArea and type shortcut characters through Textual's event loop
                repl_input.focus()
                await pilot.pause()
                assert isinstance(app.focused, TextArea)
                await pilot.press("y", "n", "1", "c")
                await pilot.pause()

                assert repl_input.text == "yn1c"
                assert panel.display
                assert panel._active
                mock_handle.assert_not_awaited()

                # Inside ApprovalPanel's own reject_reason Input, typing 'y'/'n' must not trigger menu shortcuts
                panel.query_one("#approval-options", OptionList).focus()
                await pilot.press("r")
                await pilot.pause()
                await pilot.press("y", "n")
                await pilot.pause()
                assert panel._view == "reject_reason"
                assert panel.query_one("#approval-input", Input).value == "yn"
                mock_handle.assert_not_awaited()

    async def test_approval_panel_cancel_step_two_does_not_leak_auto_approved_tools(self) -> None:
        app, repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            groups = [
                InterruptGroup(
                    interrupt_id="intr-batch",
                    actions=(
                        PendingAction(
                            name="execute", args={"command": "echo 1"}, allowed_decisions=("approve", "reject")
                        ),
                        PendingAction(
                            name="delete", args={"file_path": "/a.txt"}, allowed_decisions=("approve", "reject")
                        ),
                    ),
                )
            ]
            with (
                patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle,
                patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel,
            ):
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                # Step 1: allow for session ('a'), then Step 2: cancel ('c')
                await pilot.press("a")
                await pilot.pause()
                assert repl.runtime.auto_approved_tools == set()
                await pilot.press("c")
                await pilot.pause()

                mock_handle.assert_not_awaited()
                mock_cancel.assert_awaited_once()
                assert repl.runtime.auto_approved_tools == set()

    async def test_approval_panel_mixed_respond_and_non_ask_user_respond(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            # 1. Mixed allowed_decisions=("approve", "reject", "respond"): 'd' opens respond sub-view, Esc goes back
            mixed_group = self._single_group(
                name="lookup_user",
                args={"user_id": 7},
                allowed=("approve", "reject", "respond"),
            )
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(mixed_group, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                assert "respond" in str(footer.render())

                await pilot.press("d")
                await pilot.pause()
                assert panel._view == "respond"
                assert panel.in_subview
                assert "back" in str(footer.render())

                # Esc returns to menu instead of cancelling
                await pilot.press("escape")
                await pilot.pause()
                assert panel._view == "menu"
                assert panel.display

                # Re-enter 'd' and submit a response
                await pilot.press("d")
                await pilot.pause()
                panel.query_one("#approval-input", Input).value = "override result"
                await pilot.press("enter")
                await pilot.pause()
                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {"decisions": [{"type": "respond", "message": "override result"}]}
                }
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert "lookup_user" in str(outcomes[-1].render())
                assert "override result" in str(outcomes[-1].render())

            # 2. Direct respond-only non-ask_user tool displays tool name + args and Esc cancels directly
            direct_group = self._single_group(
                name="fetch_secret",
                args={"key": "api_token"},
                allowed=("respond",),
            )
            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                panel.start(direct_group, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                assert panel._view == "respond"
                assert not panel.in_subview
                assert "fetch_secret" in str(panel.query_one("#approval-header", Static).render())
                assert "api_token" in str(panel.query_one("#approval-details", Static).render())
                assert "cancel" in str(footer.render())

                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                assert not panel.display

    async def test_escape_and_ctrl_c_in_subview_preserve_queue_while_menu_escape_clears_queue(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            app._prompt_queue.append("queued followup")
            app._update_queue_ui()

            # Subviews: reject_reason (Esc), edit_command (Ctrl+C), edit_json (Ctrl+C)
            panel.start(
                self._single_group(name="execute", args={"command": "ls"}),
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()

            await pilot.press("r")
            await pilot.pause()
            assert panel.in_subview
            app.action_cancel_generation()
            await pilot.pause()
            assert panel._view == "menu"
            assert panel.display
            assert list(app._prompt_queue) == ["queued followup"]

            await pilot.press("e")
            await pilot.pause()
            assert panel._view == "edit_command"
            app.action_cancel_or_quit()
            await pilot.pause()
            assert panel._view == "menu"
            assert panel.display
            assert list(app._prompt_queue) == ["queued followup"]

            # Escape from menu cancels panel AND clears _prompt_queue consistently
            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                assert not panel.display
                assert list(app._prompt_queue) == []

            # Also verify edit_json + Ctrl+C returns to menu without clearing queue
            app._prompt_queue.append("second queued")
            app._update_queue_ui()
            panel.start(
                self._single_group(name="write_file", args={"file_path": "/a.txt", "content": "hi"}),
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()
            await pilot.press("e")
            await pilot.pause()
            assert panel._view == "edit_json"
            app.action_cancel_or_quit()
            await pilot.pause()
            assert panel._view == "menu"
            assert list(app._prompt_queue) == ["second queued"]

    async def test_approval_panel_edit_json_geometry_at_80x24(self) -> None:
        app, _repl = self._make_approval_app()
        async with app.run_test(size=(80, 24)) as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            big_content = "\n".join(f"line {i}" for i in range(40))
            panel.start(
                self._single_group(name="write_file", args={"file_path": "/big.txt", "content": big_content}),
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()
            await pilot.press("e")
            await pilot.pause()

            details_scroll = panel.query_one("#approval-details-scroll")
            editor = panel.query_one("#approval-editor", TextArea)
            editor_bar = panel.query_one("#approval-editor-bar")

            assert not details_scroll.display
            assert editor.display
            assert editor.region.height >= 3
            assert editor_bar.display
            assert editor_bar.region.height >= 1
            assert editor_bar.region.bottom <= 24


class TestOllamaAgentApp(unittest.IsolatedAsyncioTestCase):
    """Headless integration tests for OllamaAgentApp."""

    async def test_app_composition_and_yolo_toggle(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            # Check widgets present
            assert app.query_one(AgentHeader) is not None
            assert app.query_one(AgentFooter) is not None
            assert app.query_one(ReplInput) is not None
            assert app.query_one("#autocomplete-list", OptionList) is not None
            assert app.query_one(ApprovalPanel) is not None

            # Toggle YOLO mode and update UI
            repl_mock.runtime.yolo_mode = True
            app.update_mode_ui()
            prompt_char = app.query_one("#prompt-char")
            input_container = app.query_one("#input-container")
            assert prompt_char.styles.color.hex == "#F87171"
            assert input_container.has_class("yolo-mode")

            repl_mock.runtime.yolo_mode = False
            app.update_mode_ui()
            assert prompt_char.styles.color.hex == "#38BDF8"
            assert not input_container.has_class("yolo-mode")

    async def test_autocomplete_trigger(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            autolist = app.query_one("#autocomplete-list", OptionList)
            assert not autolist.display

            # Trigger autocomplete with /
            app.update_autocomplete("/m")
            assert autolist.display
            assert autolist.option_count == 2  # /model, /mcp

            # Aliases are documented for autocomplete
            app.update_autocomplete("/")
            all_ids = {autolist.get_option_at_index(i).id for i in range(autolist.option_count)}
            assert "/clear" in all_ids
            assert "/quit" in all_ids

            # Hide autocomplete
            app.hide_autocomplete()
            assert not autolist.display

    async def test_accept_completion_slash_command(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            inp = app.query_one(ReplInput)
            inp.text = "/mo"
            app.update_autocomplete("/mo")
            app.accept_completion(0)
            assert inp.text == "/model "

    async def test_autocomplete_subcommands(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            autolist = app.query_one("#autocomplete-list", OptionList)
            inp = app.query_one(ReplInput)

            # 1. Level 1: Subcommands for /task
            app.update_autocomplete("/task ")
            assert autolist.display
            assert autolist.option_count == 4  # list, create, run, delete

            # 1b. Level 1: Subcommands for /session including search and switch
            app.update_autocomplete("/session ")
            assert autolist.display
            assert autolist.option_count == 7  # list, search, resume, switch, new, export, delete

            # 1c. Level 1: Subcommands for /agents
            app.update_autocomplete("/agents ")
            assert autolist.display
            assert autolist.option_count == 1  # list
            app.accept_completion(0)
            assert inp.text == "/agents list "

            # 1d. Level 1: Subcommands for /queue
            app.update_autocomplete("/queue ")
            assert autolist.display
            assert autolist.option_count == 4  # clear, rm, remove, delete
            app.accept_completion(0)
            assert inp.text == "/queue clear "

            app.update_autocomplete("/session sea")
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/session search "

            # Filter subcommands
            app.update_autocomplete("/task r")
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/task run "

    async def test_autocomplete_entities(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        # Mock tasks and skills
        mock_task = MagicMock(title="My Test Task")
        repl_mock._task_ctx.task_manager.list_all.return_value = [("test-task", mock_task)]

        mock_skill = MagicMock()
        mock_skill.name = "test-skill"
        mock_skill.description = "My test skill description"
        repl_mock._skills_ctx.skill_manager.list_all.return_value = [("test-skill", mock_skill)]

        mock_rag_mgr = MagicMock()
        mock_rag_mgr.list_database_names.return_value = ["docs-db"]
        repl_mock._get_rag_ctx.return_value.rag_manager = mock_rag_mgr

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            autolist = app.query_one("#autocomplete-list", OptionList)
            inp = app.query_one(ReplInput)

            # 2. Level 2: Dynamic Task IDs for /task run
            app.update_autocomplete("/task run ")
            assert autolist.display
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/task run test-task "

            # 3. Level 2: Dynamic Skill IDs for /skill show
            app.update_autocomplete("/skill show ")
            assert autolist.display
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/skill show test-skill "

            # 4. Level 2: Dynamic RAG DBs for /rag load
            app.update_autocomplete("/rag load ")
            assert autolist.display
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/rag load docs-db "

            # 5. Level 2: Dynamic Session IDs for /session resume
            with patch(
                "ollama_agent.interfaces.tui.completion.get_available_sessions",
                return_value=[{"thread_id": "session-12345678", "steps": 5}],
            ):
                app.update_autocomplete("/session resume ")
                assert autolist.display
                assert autolist.option_count == 1
                app.accept_completion(0)
                assert inp.text == "/session resume session-12345678 "

                # 6. Non-matching entity or extra tokens hides autocomplete
                app.update_autocomplete("/session resume betybetryj......")
                assert not autolist.display
                assert autolist.option_count == 0

    async def test_autocomplete_model_entities(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.stealth_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            autolist = app.query_one("#autocomplete-list", OptionList)
            inp = app.query_one(ReplInput)

            # 7. Level 2: Dynamic Models for /model set
            _model_cache.clear()
            mock_m1 = MagicMock(model="llama3.2:latest", size=4 * 1024**3)
            mock_m2 = MagicMock(model="mistral:latest", size=5 * 1024**3)
            with patch("ollama_agent.interfaces.tui.completion._list_models_sync", return_value=[mock_m1, mock_m2]):
                app.update_autocomplete("/model set ")
                assert autolist.display
                assert autolist.option_count == 2

                app.update_autocomplete("/model set llam")
                assert autolist.option_count == 1
                app.accept_completion(0)
                assert inp.text == "/model set llama3.2:latest "

            _model_cache.clear()
            with patch(
                "ollama_agent.interfaces.tui.completion._list_models_sync",
                side_effect=OSError("Connection refused"),
            ):
                app.update_autocomplete("/model set ")
                assert not autolist.display
                assert autolist.option_count == 0

    async def test_accept_completion_file_mention(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test():
            inp = app.query_one(ReplInput)
            inp.text = "Look at @"
            with patch("ollama_agent.interfaces.tui.app.file_completions", return_value=[("src/main.py", "1.2 KB")]):
                app.update_autocomplete("Look at @")
                app.accept_completion(0)
                assert inp.text == "Look at @src/main.py "

    async def test_run_slash_commands_dispatch(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False

        def _toggle_yolo(_args: list[str]) -> None:
            repl_mock.runtime.yolo_mode = not repl_mock.runtime.yolo_mode

        def _set_effort(args: list[str]) -> None:
            if args:
                repl_mock.runtime.settings.model.reasoning_effort = args[0]

        repl_mock._get_commands.return_value = {
            "/yolo": _toggle_yolo,
            "/effort": _set_effort,
        }

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            # 1. /clear
            chat_scroll = app.query_one("#chat-scroll")
            await chat_scroll.mount(UserMessage("clear me"))
            await pilot.pause()
            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="newsess12345678") as mock_new:
                await run_slash_command(app, "/clear")
                await pilot.pause()
                assert len(list(chat_scroll.query(UserMessage))) == 0
                mock_new.assert_called_once()
                assert repl_mock.runtime.thread_id == "newsess12345678"

            # 1b. /new
            await chat_scroll.mount(UserMessage("new me"))
            await pilot.pause()
            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="newsess87654321") as mock_new2:
                await run_slash_command(app, "/new")
                await pilot.pause()
                assert len(list(chat_scroll.query(UserMessage))) == 0
                mock_new2.assert_called_once()
                assert repl_mock.runtime.thread_id == "newsess87654321"

            # 2. Unknown command
            await run_slash_command(app, "/unknown-cmd")
            assert len(list(chat_scroll.query(".system-message"))) == 0
            sys_out = app.query_one(SystemOutputWidget)
            assert sys_out.display
            assert "Unknown command" in str(sys_out.render())

            # 3. /yolo command
            await run_slash_command(app, "/yolo")
            assert repl_mock.runtime.yolo_mode

            # 5. /effort command updates header
            with patch.object(app.query_one(AgentHeader), "update_header") as mock_update_header:
                await run_slash_command(app, "/effort high")
                mock_update_header.assert_called_once()
                assert repl_mock.runtime.settings.model.reasoning_effort == "high"

    async def test_run_slash_commands_session_and_creation(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            sys_out = app.query_one(SystemOutputWidget)

            # 4. /session resume command (mounting previous conversation)
            human_msg = MagicMock(type="human", content="Past question")
            ai_msg = MagicMock(type="ai", content="Past answer")
            repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[human_msg, ai_msg])
            repl_mock.runtime.count_effective_tokens = AsyncMock(return_value=42)

            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess12345678"):
                await run_slash_command(app, "/session resume sess12345678")
                await pilot.pause()
                assert len(list(chat_scroll.query(UserMessage))) == 1
                assert len(list(chat_scroll.query(AgentResponse))) == 1
                assert len(list(chat_scroll.query(".system-message"))) == 0
                assert "Resumed session" in str(sys_out.render())

            # 6. /task create conversational dispatch
            with patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/task create my-new-task")
                mock_stream.assert_called_once()
                prompt_arg = mock_stream.call_args[0][0]
                assert "task-creator" in prompt_arg
                assert "my-new-task" in prompt_arg
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("task-creator",)

            # 7. /skill create conversational dispatch
            with patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/skill create git-commit-helper")
                mock_stream.assert_called_once()
                prompt_arg = mock_stream.call_args[0][0]
                assert "skill-creator" in prompt_arg
                assert "git-commit-helper" in prompt_arg
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("skill-creator",)

    async def test_session_resume_skips_pinned_skill_messages(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            pinned_msg = HumanMessage(
                content='<skill name="skill-creator" path="/system_skills/skill-creator/SKILL.md">\nBody\n</skill>',
                additional_kwargs={
                    "lc_source": "pinned_skill",
                    "skill": {"name": "skill-creator", "path": "/system_skills/skill-creator/SKILL.md"},
                },
            )
            human_msg = HumanMessage(content="Real user question")
            ai_msg = AIMessage(content="Real assistant reply")
            repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[human_msg, pinned_msg, ai_msg])
            repl_mock.runtime.count_effective_tokens = AsyncMock(return_value=42)

            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess12345678"):
                await run_slash_command(app, "/session resume sess12345678")
                await pilot.pause()

            user_widgets = list(chat_scroll.query(UserMessage))
            ai_widgets = list(chat_scroll.query(AgentResponse))
            assert len(user_widgets) == 1
            assert user_widgets[0].text == "Real user question"
            assert len(ai_widgets) == 1
            assert ai_widgets[0].initial_text == "Real assistant reply"

    async def test_session_resume_restores_pending_interrupt_and_resets_approvals(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.auto_approved_tools.add("execute")
        pending_intr = SimpleNamespace(
            id="intr-resumed",
            value={
                "action_requests": [{"name": "delete", "args": {"file_path": "/old.txt"}}],
                "review_configs": [{"action_name": "delete", "allowed_decisions": ["approve", "edit", "reject"]}],
            },
        )
        repl_mock.runtime.get_pending_interrupts = AsyncMock(return_value=(pending_intr,))
        repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[HumanMessage(content="Delete old.txt")])

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess99999999"):
                await run_slash_command(app, "/session resume sess99999999")
                await pilot.pause()

            repl_mock.runtime.reset_session_approvals.assert_called_once()
            assert repl_mock.runtime.auto_approved_tools == set()
            repl_mock.runtime.get_pending_interrupts.assert_awaited_once_with("sess99999999")
            panel = app.query_one(ApprovalPanel)
            assert app._is_approval_pending
            assert panel.display
            assert "delete" in str(panel.query_one("#approval-header", Static).render())

    async def test_new_session_slash_command_calls_reset_session_approvals(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.auto_approved_tools.add("write_file")
        app = OllamaAgentApp(repl_mock)

        async with app.run_test() as pilot:
            await run_slash_command(app, "/new")
            await pilot.pause()

        repl_mock.runtime.reset_session_approvals.assert_called_once()
        assert repl_mock.runtime.auto_approved_tools == set()

    async def test_task_run_restores_runtime_settings(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "chat-model"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.reload = AsyncMock()
        repl_mock._rag_ctx = None

        task = MagicMock(title="My Task", model="task-model", reasoning_effort="high", prompt="Do things")
        task.render.return_value = "Do things"
        repl_mock._task_ctx.resolve_task.return_value = ("my-task", task)

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            with (
                patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream,
                patch(
                    "ollama_agent.interfaces.tui.commands.apply_task_settings", wraps=apply_task_settings
                ) as mock_apply,
            ):
                await run_slash_command(app, "/task run my-task -y")
                await pilot.pause()

            mock_apply.assert_called_once_with(repl_mock.runtime.settings, task)
            task.render.assert_called_once_with({})
            mock_stream.assert_awaited_once()
            assert mock_stream.call_args[0][0] == "Do things"

            # Runtime values are restored after the task finished (nothing persists).
            assert repl_mock.runtime.settings.model.name == "chat-model"
            assert repl_mock.runtime.settings.model.reasoning_effort == "medium"
            assert not repl_mock.runtime.yolo_mode
            assert repl_mock.runtime.reload.await_count == 2

    async def test_task_run_with_variables_in_repl(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "chat-model"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.reload = AsyncMock()
        repl_mock._rag_ctx = None

        task = MagicMock(title="Param Task", model="task-model", reasoning_effort="high", prompt="P")
        task.render.return_value = "Rendered: file=src/app.py mode=strict"
        repl_mock._task_ctx.resolve_task.return_value = ("param-task", task)

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            with patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/task run param-task file=src/app.py mode=strict")
                await pilot.pause()

            task.render.assert_called_once_with({"file": "src/app.py", "mode": "strict"})
            mock_stream.assert_awaited_once()
            assert mock_stream.call_args[0][0] == "Rendered: file=src/app.py mode=strict"

    async def test_task_run_invalid_var_in_repl_shows_notice(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "chat-model"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.reload = AsyncMock()
        repl_mock._rag_ctx = None

        task = MagicMock(title="Param Task", model="task-model", reasoning_effort="high")
        repl_mock._task_ctx.resolve_task.return_value = ("param-task", task)

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            with (
                patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream,
                patch.object(app, "show_system_notice") as mock_notice,
            ):
                await run_slash_command(app, "/task run param-task invalid_var")
                await pilot.pause()

            mock_stream.assert_not_called()
            mock_notice.assert_called_once()
            assert "invalid_var" in mock_notice.call_args[0][0]

    async def test_task_run_template_error_in_repl_shows_notice(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "chat-model"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock.runtime.yolo_mode = False
        repl_mock.runtime.reload = AsyncMock()
        repl_mock._rag_ctx = None

        task = MagicMock(title="Param Task", model="task-model", reasoning_effort="high")
        task.render.side_effect = ValueError("Missing required input: file")
        repl_mock._task_ctx.resolve_task.return_value = ("param-task", task)

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            with (
                patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_stream,
                patch.object(app, "show_system_notice") as mock_notice,
            ):
                await run_slash_command(app, "/task run param-task")
                await pilot.pause()

            mock_stream.assert_not_called()
            mock_notice.assert_called_once()
            assert "Missing required input: file" in mock_notice.call_args[0][0]

    async def test_tui_streaming_renderer_events(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.runtime.settings.model.name = "gemma4:26b"
        repl_mock.runtime.settings.model.reasoning_effort = "medium"
        repl_mock._rag_ctx = None
        repl_mock.runtime.yolo_mode = False

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            await pilot.pause()

            renderer = _TUIStreamingRenderer(app, chat_scroll, agent_msg)
            renderer.on_reasoning_delta({"type": "reasoning_delta", "content": "Let me think..."})
            renderer.on_text_delta({"type": "text_delta", "content": "Done response"})
            renderer.on_tool_call(
                {
                    "type": "tool_call",
                    "name": "file_search",
                    "agent_name": "worker",
                    "summary": "*.py",
                    "call_id": "call-1",
                }
            )
            renderer.on_tool_output(
                {
                    "type": "tool_output",
                    "agent_name": "worker",
                    "name": "file_search",
                    "call_id": "call-1",
                    "output_len": 64,
                    "duration_ms": 85,
                }
            )
            renderer.on_warning({"type": "warning", "content": "Rate limit warning"})
            renderer.on_error({"type": "error", "content": "Something failed"})
            renderer.close()

            tool_calls = list(agent_msg.query(ToolCallMessage))
            assert len(tool_calls) == 1
            rendered_tool = str(tool_calls[0].render())
            assert "✓" in rendered_tool
            assert "[worker]" in rendered_tool
            assert "file_search" in rendered_tool
            assert "*.py" in rendered_tool
            assert "64 chars" in rendered_tool
            assert "85ms" in rendered_tool
            sys_msgs = agent_msg.query(".system-message")
            assert len(sys_msgs) == 2

    async def test_welcome_banner_content_and_refresh_on_slash_commands(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.settings.model.name = "qwen2.5-coder:32b"
        repl_mock.runtime.settings.model.reasoning_effort = "high"
        repl_mock._rag_ctx = None

        def _set_model(args: list[str]) -> None:
            repl_mock.runtime.settings.model.name = args[-1]

        def _set_effort(args: list[str]) -> None:
            repl_mock.runtime.settings.model.reasoning_effort = args[-1]

        def _load_rag(args: list[str]) -> None:
            rag_ctx = MagicMock()
            rag_ctx.rag_manager.current_database = args[-1]
            repl_mock._rag_ctx = rag_ctx

        repl_mock._get_commands.return_value = {
            "/model": _set_model,
            "/effort": _set_effort,
            "/rag": _load_rag,
        }

        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            chat_scroll = app.query_one("#chat-scroll")
            assert welcome.display
            assert not chat_scroll.display

            initial = str(welcome.render())
            assert "ollama-agent" in initial
            assert "qwen2.5-coder:32b" in initial
            assert "high" in initial
            assert _format_cwd() in initial
            for hint in ("commands", "files", "complete", "newline"):
                assert hint in initial
            assert "RAG:" not in initial

            await run_slash_command(app, "/model set llama3.2:latest")
            await pilot.pause()
            assert "llama3.2:latest" in str(welcome.render())

            await run_slash_command(app, "/effort low")
            await pilot.pause()
            assert "low" in str(welcome.render())

            await run_slash_command(app, "/rag load docs_db")
            await pilot.pause()
            with_rag = str(welcome.render())
            assert "RAG:" in with_rag
            assert "docs_db" in with_rag

    async def test_welcome_banner_hidden_on_turn_and_restored_on_new_and_clear(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        app = OllamaAgentApp(repl_mock)

        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            assert welcome.display
            assert not chat_scroll.display

            # mount_turn_widgets hides WelcomeBanner and shows #chat-scroll
            app.mount_turn_widgets("First turn")
            await pilot.pause()
            assert not welcome.display
            assert chat_scroll.display

            # /new restores WelcomeBanner
            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="sess-new-1"):
                await run_slash_command(app, "/new")
                await pilot.pause()
            assert welcome.display
            assert not chat_scroll.display

            # /clear restores WelcomeBanner after a turn
            app.mount_turn_widgets("Second turn")
            await pilot.pause()
            assert not welcome.display
            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="sess-new-2"):
                await run_slash_command(app, "/clear")
                await pilot.pause()
            assert welcome.display
            assert not chat_scroll.display

    async def test_welcome_banner_transitions_on_session_resume_and_delete(self) -> None:
        repl_mock = make_mock_repl()
        repl_mock.console = Console(file=io.StringIO())
        repl_mock.runtime.thread_id = "active1234"

        def _fake_delete(args: list[str]) -> None:
            repl_mock.console.print(f"[green]✓ Deleted session: {args[1]}[/green]")

        repl_mock._get_commands.return_value = {"/session": _fake_delete}
        app = OllamaAgentApp(repl_mock)

        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)

            # /session resume with messages hides WelcomeBanner
            repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[HumanMessage(content="Past msg")])
            repl_mock.runtime.get_pending_interrupts = AsyncMock(return_value=())
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess-with-msgs"):
                await run_slash_command(app, "/session resume sess-with-msgs")
                await pilot.pause()
            assert not welcome.display
            assert chat_scroll.display

            # /session resume of an empty thread shows WelcomeBanner again
            repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[])
            repl_mock.runtime.get_pending_interrupts = AsyncMock(return_value=())
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess-empty"):
                await run_slash_command(app, "/session resume sess-empty")
                await pilot.pause()
            assert welcome.display
            assert not chat_scroll.display

            # /session resume with pending interrupts (even with no messages) hides WelcomeBanner
            pending_intr = SimpleNamespace(
                id="intr-only",
                value={"action_requests": [{"name": "execute", "args": {"command": "ls"}}]},
            )
            repl_mock.runtime.get_thread_messages = AsyncMock(return_value=[])
            repl_mock.runtime.get_pending_interrupts = AsyncMock(return_value=(pending_intr,))
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="active1234"):
                await run_slash_command(app, "/session resume active1234")
                await pilot.pause()
            assert not welcome.display
            assert chat_scroll.display

            # /session delete of active thread restores WelcomeBanner
            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="sess-after-del"):
                await run_slash_command(app, "/session delete active1234")
                await pilot.pause()
            assert welcome.display
            assert not chat_scroll.display

    async def test_layout_and_alignment_wide_and_narrow(self) -> None:
        for size in ((180, 40), (80, 30)):
            width, _height = size
            with self.subTest(size=size):
                repl_mock = make_mock_repl()
                app = OllamaAgentApp(repl_mock)
                async with app.run_test(size=size) as pilot:
                    chat_scroll, agent_msg = app.mount_turn_widgets("Check layout alignment")
                    agent_msg.append_text("Agent response on the left.")
                    agent_msg.flush_text()
                    await pilot.pause()

                    header = app.query_one(AgentHeader)
                    footer = app.query_one(AgentFooter)
                    user_msg = chat_scroll.query_one(UserMessage)
                    user_role = user_msg.query_one(".user-role")
                    user_content = user_msg.query_one(".user-content")
                    input_container = app.query_one("#input-container")

                    assert header.region.x == 0
                    assert header.region.width == width
                    assert header.styles.text_align == "center"

                    assert footer.region.x == 0
                    assert footer.region.width == width
                    assert footer.styles.text_align == "center"

                    assert user_msg.region.width == chat_scroll.content_region.width
                    assert user_role.styles.text_align == "right"
                    assert user_content.styles.text_align == "right"

                    assert agent_msg.region.x == 2

                    expected_input_width = (
                        width - input_container.styles.margin.left - input_container.styles.margin.right
                    )
                    assert input_container.region.x == input_container.styles.margin.left
                    assert input_container.region.width == expected_input_width

    async def test_tool_call_pre_mount_stop_orphan_isolation_and_subagent_resume(self) -> None:
        repl_mock = make_mock_repl()
        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            chat_scroll, agent_msg = app.mount_turn_widgets("Run subagent")

            # 1. finish_generation() before ToolCallMessage.on_mount() must never leak a spinner timer
            pre_mount_tool = agent_msg.add_tool_call("read_file", summary="a.py", call_id="c-early")
            agent_msg.finish_generation()
            await pilot.pause()
            assert pre_mount_tool._status == "stopped"
            assert pre_mount_tool._spinner_timer is None
            assert "•" in str(pre_mount_tool.render())

            # 2. Orphan complete_tool_call with mismatched call_id must NOT hijack an active outer task
            outer_task = agent_msg.add_tool_call("task", agent="reviewer", summary="Check PR", call_id="c-task")
            await pilot.pause()
            orphan = agent_msg.complete_tool_call(42, agent="helper", name="grep", call_id="c-unknown")
            await pilot.pause()
            assert orphan is not outer_task
            assert outer_task._status == "running"
            assert outer_task in agent_msg._active_tools

            # 3. Interrupt pause preserves active outer task and resume deduplicates by call_id
            agent_msg.finish_generation(preserve_active=True)
            assert outer_task._spinner_timer is None
            assert outer_task._status == "running"
            resumed = agent_msg.add_tool_call("task", agent="reviewer", summary="Check PR", call_id="c-task")
            await pilot.pause()
            assert resumed is outer_task
            assert outer_task._spinner_timer is not None
            assert len(list(agent_msg.query(ToolCallMessage))) == 3

            # 4. Completing outer task finishes cleanly and stale pending approvals clear on finish_generation
            agent_msg.complete_tool_call(320, agent="reviewer", name="task", call_id="c-task", duration_ms=1200)
            assert outer_task._status == "ok"
            agent_msg.add_approval_outcome(
                variant="approved",
                tool_name="write_file",
                arg_summary="stale.txt",
                outcome_label="Approved",
            )
            assert len(agent_msg._pending_approvals) == 1
            agent_msg.finish_generation()
            assert agent_msg._pending_approvals == []
            assert chat_scroll.display

    async def test_approval_panel_edit_outcome_displays_edited_arguments(self) -> None:
        repl_mock = make_mock_repl()
        app = OllamaAgentApp(repl_mock)
        async with app.run_test() as pilot:
            chat_scroll, agent_msg = app.mount_turn_widgets("Edit command")
            panel = app.query_one(ApprovalPanel)
            groups = [
                InterruptGroup(
                    interrupt_id="intr-edit",
                    actions=(
                        PendingAction(
                            name="execute",
                            args={"command": "rm -rf ./tmp"},
                            allowed_decisions=("approve", "edit", "reject"),
                        ),
                    ),
                )
            ]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock):
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                await pilot.press("e")
                await pilot.pause()
                inp = panel.query_one("#approval-input", Input)
                inp.value = "ls -la ./tmp"
                await pilot.press("enter")
                await pilot.pause()

            outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
            assert len(outcomes) == 1
            rendered = str(outcomes[0].render())
            assert "ls -la ./tmp" in rendered
            assert "rm -rf ./tmp" not in rendered
            assert "Edited" in rendered


class TestOllamaREPLUnit(unittest.IsolatedAsyncioTestCase):
    """Unit tests for OllamaREPL helper methods and lifecycle."""

    def test_repl_yolo_handler(self) -> None:
        runtime_mock = make_mock_runtime()
        runtime_mock.yolo_mode = False
        runtime_mock.settings.hitl = HITLSettings(interrupt_read_paths=["/agent/**"])
        repl = OllamaREPL(runtime=runtime_mock)
        repl.console = Console(file=io.StringIO())
        OllamaAgentApp(repl)

        # /yolo is synchronous and never reloads the graph (even with interrupt_*_paths configured)
        repl._handle_yolo_cmd([])
        assert runtime_mock.yolo_mode
        repl._handle_yolo_cmd(["off"])
        assert not runtime_mock.yolo_mode
        repl._handle_yolo_cmd(["on"])
        assert runtime_mock.yolo_mode
        runtime_mock.reload.assert_not_called()

    async def test_repl_cleanup_closes_rag_and_runtime(self) -> None:
        runtime_mock = make_mock_runtime(aclose=AsyncMock())
        repl = OllamaREPL(runtime=runtime_mock)

        rag_ctx_mock = MagicMock()
        rag_ctx_mock.rag_manager.aclose = AsyncMock()
        repl._rag_ctx = rag_ctx_mock

        await repl.cleanup()
        rag_ctx_mock.rag_manager.aclose.assert_awaited_once()
        runtime_mock.aclose.assert_awaited_once()

    async def test_repl_cleanup_without_rag_still_closes_runtime(self) -> None:
        runtime_mock = make_mock_runtime(aclose=AsyncMock())
        repl = OllamaREPL(runtime=runtime_mock)
        repl._rag_ctx = None

        await repl.cleanup()
        runtime_mock.aclose.assert_awaited_once()

    async def test_slash_command_output_renders_in_system_output_not_in_chat(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            sys_out = app.query_one(SystemOutputWidget)

            async def fake_handler(_args: list[str]) -> None:
                repl.console.print("Models: llama3, mistral")

            with patch.dict(app.repl._get_commands(), {"/model": fake_handler}):
                await run_slash_command(app, "/model list")
                await pilot.pause()

            # Chat scroll MUST remain completely clean of system messages
            assert len(list(chat_scroll.query(".system-message"))) == 0
            assert len(list(chat_scroll.query(UserMessage))) == 0
            assert len(list(chat_scroll.query(AgentResponse))) == 0

            # System output widget MUST be visible and contain the captured output
            assert sys_out.display
            rendered = str(sys_out.render())
            assert "/model list" in rendered
            assert "Models: llama3, mistral" in rendered

    async def test_esc_dismisses_system_output_when_idle(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test():
            sys_out = app.query_one(SystemOutputWidget)
            app.show_system_notice("A notice to dismiss")
            assert sys_out.display

            # Press Escape when idle
            app.action_cancel_generation()
            assert not sys_out.display

    async def test_submitting_new_prompt_dismisses_system_output(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            sys_out = app.query_one(SystemOutputWidget)

            app.show_system_notice("Previous notice")
            assert sys_out.display

            with patch.object(app, "_run_stream", new_callable=AsyncMock):
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "Hello agent"))
                await pilot.pause()

            assert not sys_out.display

    async def test_esc_dismisses_system_output_without_cancelling_active_worker(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test():
            sys_out = app.query_one(SystemOutputWidget)
            mock_worker = MagicMock()
            app._is_generating = True
            app._current_worker = mock_worker

            # Show system output (e.g. from /model list while generating)
            app.show_system_output("Models list...", title="/model list")
            assert sys_out.display

            # First Escape: dismisses SystemOutputWidget, worker remains untouched
            app.action_cancel_generation()
            assert not sys_out.display
            mock_worker.cancel.assert_not_called()

            # Second Escape: now that SystemOutputWidget is closed, cancels worker
            app.action_cancel_generation()
            mock_worker.cancel.assert_called_once()

    async def test_widgets_adapt_height_without_limits(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test(size=(120, 50)) as pilot:
            sys_out = app.query_one(SystemOutputWidget)
            content = "\n".join([f"line {i}" for i in range(20)])
            app.show_system_output(content, title="/mcp list")
            await pilot.pause()
            assert sys_out.outer_size.height >= 22

            q = app.query_one(PromptQueueWidget)
            for i in range(4):
                app._prompt_queue.append(f"Item {i}")
            app._update_queue_ui()
            await pilot.pause()
            assert q.outer_size.height >= 7

    async def test_repl_input_load_history_handles_history_error(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        with (
            patch(
                "ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts",
                side_effect=HistoryError("Corrupt DB"),
            ),
            patch.object(app, "show_system_notice") as mock_notice,
        ):
            async with app.run_test() as pilot:
                await pilot.pause()
                input_widget = app.query_one(ReplInput)
                mock_notice.assert_called_once()
                notice_text = mock_notice.call_args[0][0]
                assert "Prompt history unavailable" in notice_text
                assert input_widget._history == []

    async def test_immediate_command_does_not_drain_queue(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test():
            app._prompt_queue.append("Pending prompt")
            with patch.object(app, "_process_next_in_queue") as mock_drain:
                await run_slash_command(app, "/yolo")
                mock_drain.assert_not_called()

    async def test_esc_cancels_docked_approval_panel(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            interrupt_event = {
                "type": "interrupt",
                "interrupts": [
                    SimpleNamespace(
                        id="intr-esc",
                        value={"action_requests": [{"name": "execute", "args": {"command": "rm -rf"}}]},
                    )
                ],
            }
            app.show_approval_panel(interrupt_event, chat_scroll, agent_msg)
            await pilot.pause()

            panel = app.query_one(ApprovalPanel)
            assert panel.display
            assert app._is_approval_pending

            app.action_cancel_generation()
            await pilot.pause()
            assert not panel.display
            assert not panel._active
            assert not app._is_approval_pending
            outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
            assert len(outcomes) == 1
            assert "Cancelled" in str(outcomes[0].render())

    async def test_enter_submits_when_input_already_matches_highlighted_completion(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            autolist = app.query_one("#autocomplete-list", OptionList)

            # Complete a no-arg command -> popup should stay hidden
            inp.text = "/cl"
            app.update_autocomplete("/cl")
            assert autolist.display
            app.accept_completion(0)
            await pilot.pause()
            assert inp.text == "/clear"
            assert not autolist.display

            # When popup is open and text matches highlighted option, Enter submits directly
            inp.text = "/model"
            app.update_autocomplete("/model")
            assert autolist.display
            with patch.object(inp, "post_message") as mock_post:
                inp.on_key(events.Key("enter", "\r"))
                assert not autolist.display
                mock_post.assert_called_once()
                submitted_msg = mock_post.call_args[0][0]
                assert isinstance(submitted_msg, ReplInput.Submitted)
                assert submitted_msg.value == "/model"

    def test_file_completions_subdirectory_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subdir = root / "src"
            subdir.mkdir()
            (subdir / "main.py").write_text("print(1)", encoding="utf-8")
            (subdir / "other.py").write_text("print(2)", encoding="utf-8")

            with patch("pathlib.Path.cwd", return_value=root):
                results = list(file_completions("src/m"))
                paths = [p for p, _ in results]
                assert "src/main.py" in paths
                assert "src/other.py" not in paths

    async def test_thinking_after_text_flushes_text_in_order(self) -> None:
        class OrderTestApp(App):
            def __init__(self) -> None:
                super().__init__()
                self.repl = MagicMock()
                self.repl.runtime.settings.runtime.collapse_thinking = True

            def compose(self) -> ComposeResult:
                yield AgentResponse()

        app = OrderTestApp()
        async with app.run_test():
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_text("First text block")
            text_widget = agent_msg.current_text_widget
            assert text_widget is not None
            # Appending thinking after text must flush the buffered text first
            with patch.object(agent_msg, "flush_text", wraps=agent_msg.flush_text) as mock_flush:
                agent_msg.append_thinking("Second thinking block")
                mock_flush.assert_called_once()
            assert agent_msg.current_text_widget is None
            assert agent_msg.current_thinking is not None

    async def test_multiline_history_navigation_places_cursor_at_end(self) -> None:
        class HistoryCursorApp(App):
            def compose(self) -> ComposeResult:
                yield OptionList(id="autocomplete-list")
                yield ReplInput(id="repl-input")

        app = HistoryCursorApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test() as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.add_history_entry("line one\nline two longer")
                inp._handle_history_key(events.Key("up", "up"))
                assert inp.cursor_location == (1, len("line two longer"))

    def test_main_screen_forward_event_catches_detached_widget_region_error(self) -> None:
        screen = MainScreen()
        screen._select_state = MagicMock(end=None)
        with (
            patch(
                "textual.screen.Screen._forward_event",
                side_effect=AttributeError("'NoneType' object has no attribute 'region'"),
            ),
            self.assertLogs("ollama_agent.interfaces.tui.screens", level="WARNING") as logs,
        ):
            screen._forward_event(MagicMock())
            assert screen._select_state is None
        assert len(logs.records) == 1

    def test_main_screen_forward_event_reraises_other_attribute_errors(self) -> None:
        screen = MainScreen()
        event = MagicMock()
        with (
            patch(
                "textual.screen.Screen._forward_event",
                side_effect=AttributeError("some other attribute error"),
            ),
            pytest.raises(AttributeError),
        ):
            screen._forward_event(event)

    async def test_approval_cancel_aborts_without_resuming_stream_and_runs_cleanup(self) -> None:
        runtime_mock = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            await pilot.pause()

            cleanup_mock = AsyncMock()
            app._post_stream_cleanup = cleanup_mock
            app._is_approval_pending = True

            with (
                patch.object(app, "_run_stream", new_callable=AsyncMock) as mock_run_stream,
                patch.object(app, "show_system_notice") as mock_notice,
            ):
                await app.cancel_approval()
                mock_run_stream.assert_not_awaited()
                cleanup_mock.assert_awaited_once()
                assert not app._is_approval_pending
                assert app._post_stream_cleanup is None
                mock_notice.assert_called_once()
                assert "Approval cancelled" in str(mock_notice.call_args[0][0])

    async def test_slash_session_delete_current_resets_session_and_dismisses_approval(self) -> None:
        runtime_mock = make_mock_runtime()
        runtime_mock.thread_id = "abcd1234"
        repl = OllamaREPL(runtime=runtime_mock)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll")
            await chat_scroll.mount(UserMessage("Hello"))
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            interrupt_event = {
                "type": "interrupt",
                "interrupts": [
                    SimpleNamespace(
                        id="intr-del",
                        value={"action_requests": [{"name": "execute", "args": {"command": "ls"}}]},
                    )
                ],
            }
            app.show_approval_panel(interrupt_event, chat_scroll, agent_msg)
            await pilot.pause()

            panel = app.query_one(ApprovalPanel)
            assert app._is_approval_pending
            assert panel.display

            def fake_delete(args: list[str]) -> None:
                repl.console.print(f"[green]✓ Deleted session: {args[1]}[/green]")

            repl._commands = {"/session": fake_delete}
            await run_slash_command(app, "/session delete abcd1234")
            await pilot.pause()

            assert not app._is_approval_pending
            assert not panel.display
            assert not panel._active
            assert runtime_mock.thread_id != "abcd1234"
            assert len(chat_scroll.children) == 0

    async def test_task_run_hitl_approval_cancel_restores_settings(self) -> None:
        runtime_mock = make_mock_runtime()
        runtime_mock.settings = Settings()
        runtime_mock.settings.model.name = "base-model:latest"
        runtime_mock.settings.model.reasoning_effort = "low"
        repl = OllamaREPL(runtime=runtime_mock)
        task = Task(title="Deploy", prompt="Run deploy", model="task-model:70b", reasoning_effort="high")
        repl._task_ctx.task_manager.save("deploy", task)
        app = OllamaAgentApp(repl)

        async def fake_stream_events(rt: object, _prompt: object, renderer: object, **_kw: object) -> None:
            interrupt_obj = SimpleNamespace(
                id="intr-deploy",
                value={"action_requests": [{"name": "execute", "args": {"command": "deploy.sh"}}]},
            )
            await renderer.handle_interrupt({"interrupts": [interrupt_obj]}, rt)  # type: ignore[attr-defined]

        async with app.run_test() as pilot:
            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=fake_stream_events):
                await run_slash_command(app, "/task run deploy")
                await pilot.pause()

            # Task override is active in runtime while paused at HITL approval
            assert app._is_approval_pending
            assert runtime_mock.settings.model.name == "task-model:70b"
            assert runtime_mock.settings.model.reasoning_effort == "high"

            # Cancel approval via Escape -> restores runtime model/effort and calls cancel_approval once
            with patch.object(app, "cancel_approval", wraps=app.cancel_approval) as spy_cancel:
                app.action_cancel_generation()
                await pilot.pause()
                assert spy_cancel.call_count == 1

            assert not app._is_approval_pending
            assert runtime_mock.settings.model.name == "base-model:latest"
            assert runtime_mock.settings.model.reasoning_effort == "low"

    def test_model_autocomplete_negative_cache_and_background_refresh(self) -> None:
        mock_m1 = MagicMock(model="qwen3:8b", size=4 * 1024**3)
        mock_m2 = MagicMock(model="gemma4:26b", size=8 * 1024**3)

        # 1. Negative caching: connection error is cached so subsequent keystrokes don't re-fetch
        _model_cache.clear()
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            side_effect=OSError("Connection refused"),
        ) as mock_fetch_err:
            assert _get_cached_models("http://unreachable:11434") == []
            assert _get_cached_models("http://unreachable:11434") == []
            assert mock_fetch_err.call_count == 1

        # 2. Expired TTL returns cached value immediately and refreshes in background thread
        _model_cache.clear()
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            return_value=[mock_m2],
        ):
            key = "http://localhost:11434"
            _model_cache[key] = (time.monotonic() - 20.0, [mock_m1])
            immediate = _get_cached_models(key)
            assert immediate == [mock_m1]
            for _ in range(20):
                if _model_cache[key][1] == [mock_m2]:
                    break
                time.sleep(0.005)
            assert _model_cache[key][1] == [mock_m2]

    @patch("ollama.Client")
    def test_list_models_sync(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_resp = MagicMock(models=[MagicMock(model="gemma4:26b"), MagicMock(model="qwen3:32b")])
        mock_client.list.return_value = mock_resp
        mock_client_cls.return_value = mock_client

        models = _list_models_sync("http://localhost:11434")
        assert len(models) == 2
        assert models[0].model == "gemma4:26b"
        assert models[1].model == "qwen3:32b"

    def test_effort_slash_completions(self) -> None:
        runtime = MagicMock()
        runtime.model.show_info = MagicMock(thinking={"values": ["low", "high", "max"], "default": "max"})
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        comps = slash_completions("/effort ", app.repl, list(app._prompt_queue))
        comp_map = {cmd: text.plain for cmd, text in comps}

        assert "/effort default" in comp_map
        assert "(model default)" in comp_map["/effort default"]

        assert "/effort max" in comp_map
        assert "(default)" in comp_map["/effort max"]

        assert "/effort low" in comp_map
        assert "/effort high" in comp_map
