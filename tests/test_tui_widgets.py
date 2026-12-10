"""Unit and Pilot tests for TUI widgets, streaming renderer, and MainScreen."""

from __future__ import annotations

import asyncio
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from conftest import make_mock_repl, make_mock_runtime
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.content import Content
from textual.widgets import Collapsible, Markdown, OptionList, Static
from textual.widgets.text_area import Selection

from ollama_agent.agent.episodic_memory import HistoryError
from ollama_agent.i18n import _, set_locale
from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.renderer import _TUIStreamingRenderer
from ollama_agent.interfaces.tui.screens import MainScreen
from ollama_agent.interfaces.tui.widgets import (
    AgentFooter,
    AgentHeader,
    AgentResponse,
    PromptQueueWidget,
    ReplInput,
    SystemOutputWidget,
    UserMessage,
    WelcomeBanner,
)
from ollama_agent.interfaces.tui.widgets.messages import (
    _OUTCOME_STYLES,
    _SPINNER_FRAMES,
    ApprovalOutcomeMessage,
    ToolCallMessage,
)
from ollama_agent.interfaces.tui.widgets.welcome import _format_cwd


class _ResponseHarnessApp(App[None]):
    def __init__(self, *, collapse_thinking: bool = True) -> None:
        super().__init__()
        self._collapse_thinking = collapse_thinking

    def compose(self) -> ComposeResult:
        yield AgentResponse(collapse_thinking=self._collapse_thinking)


class _InputHarnessApp(App[None]):
    def compose(self) -> ComposeResult:
        yield OptionList(id="autocomplete-list")
        yield ReplInput(id="repl-input")

    def on_mount(self) -> None:
        self.query_one("#autocomplete-list", OptionList).display = False


class _ScrollHarnessApp(App[None]):
    def compose(self) -> ComposeResult:
        with ScrollableContainer(id="chat-scroll"):
            for i in range(60):
                yield Static(f"line {i}")
            yield AgentResponse(collapse_thinking=True)


class TestHeaderFooterAndWelcome(unittest.TestCase):
    """Tests for AgentHeader, AgentFooter, WelcomeBanner, UserMessage, and SystemOutputWidget."""

    def test_agent_header_format_default_zero_and_badges(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime(last_context_tokens=2048))
        header = AgentHeader(repl)
        header.update_header()
        rendered = str(header.render())
        assert "ollama-agent" in rendered
        assert "qwen2.5-coder:32b" in rendered
        assert "high" in rendered
        assert "Context:" in rendered
        assert "2.0k/16.4k" in rendered
        assert "YOLO: ON" not in rendered
        assert "STEALTH: ON" not in rendered

        repl.runtime.last_context_tokens = 0
        header.update_header()
        assert "0/16.4k (0%)" in str(header.render())

        repl.runtime.settings.model.context_window = 8192
        repl.runtime.effective_context_window = 8192
        repl.runtime.last_context_tokens = 7500
        repl.runtime.yolo_mode = True
        repl._rag_ctx = MagicMock(rag_manager=MagicMock(current_database="docs_db"))
        header.update_header()
        yolo_rag = str(header.render())
        assert "YOLO: ON" in yolo_rag
        assert "docs_db" in yolo_rag
        assert "Context:" in yolo_rag

    def test_agent_footer_states_queue_and_80col_fit(self) -> None:
        footer = AgentFooter()
        footer.update_footer()
        idle_text = str(footer.render())
        assert "interrupt" in idle_text
        assert "commands" in idle_text

        footer.set_generating(True)
        assert "Generating response" in str(footer.render())

        footer.set_approval(True)
        appr_text = str(footer.render())
        assert "Approval required" in appr_text
        assert "approve" in appr_text
        assert "edit" in appr_text
        assert "reject" in appr_text
        assert "reason" in appr_text
        assert "allow" in appr_text
        assert "respond" not in appr_text
        assert len(appr_text) <= 78

        footer.set_approval(True, mode="menu", allowed=("approve", "reject"))
        restricted = str(footer.render())
        assert "approve" in restricted
        assert "reject" in restricted
        assert "edit" not in restricted

        footer.set_approval(True, mode="menu", allowed=("approve", "reject", "respond"))
        assert "respond" in str(footer.render())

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

        footer.set_queued_count(3)
        assert "3 queued" in str(footer.render())
        footer.set_approval(False)
        assert "3 queued" in str(footer.render())
        footer.set_generating(False)
        assert "interrupt" in str(footer.render())
        footer.set_queued_count(0)
        assert "queued" not in str(footer.render())

    def test_format_cwd_variants(self) -> None:
        home = Path("/home/tester")
        with patch.object(Path, "home", return_value=home):
            with patch.object(Path, "cwd", return_value=home):
                assert _format_cwd() == "~"
            with patch.object(Path, "cwd", return_value=home / "projects" / "demo"):
                assert _format_cwd() == "~/projects/demo"
            with patch.object(Path, "cwd", return_value=Path("/opt/workspace/demo")):
                assert _format_cwd() == "/opt/workspace/demo"

    def test_welcome_banner_displays_metadata_and_rag(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        banner = WelcomeBanner(repl)
        with patch("ollama_agent.interfaces.tui.widgets.welcome._format_cwd", return_value="~/workspace"):
            banner.update_welcome()
            initial = str(banner.render())
            assert "ollama-agent" in initial
            assert "qwen2.5-coder:32b" in initial
            assert "high" in initial
            assert "~/workspace" in initial
            for hint in ("commands", "files", "complete", "newline"):
                assert hint in initial
            assert "RAG:" not in initial

            repl._rag_ctx = MagicMock(rag_manager=MagicMock(current_database="docs_db"))
            banner.update_welcome()
            with_rag = str(banner.render())
            assert "RAG:" in with_rag
            assert "docs_db" in with_rag

    def test_user_message_compose(self) -> None:
        msg = UserMessage("How do I build a minimal CLI?")
        composed = list(msg.compose())
        assert len(composed) == 2
        assert "you" in str(composed[0].render())
        assert str(composed[1].render()) == "How do I build a minimal CLI?"

    def test_tool_call_message_formatting(self) -> None:
        tc = ToolCallMessage("read_file", agent_name="researcher", summary="README.md")
        running = str(tc.render())
        assert "read_file" in running
        assert "[researcher]" in running
        assert "README.md" in running

        tc.complete(output_len=256, duration_ms=120)
        completed = str(tc.render())
        assert "✓" in completed
        assert "256 chars" in completed
        assert "120ms" in completed

    def test_system_output_widget_lifecycle_and_plain_str_escaping(self) -> None:
        widget = SystemOutputWidget()
        assert not widget.display

        widget.show_notice("🛑 Prompt queue cleared.")
        assert widget.display
        assert "Prompt queue cleared" in str(widget.render())

        widget.show_output("[bold red]literal[/bold red] content", title="/model list")
        assert widget.display
        rendered = widget.render()
        plain = rendered.plain if isinstance(rendered, Text) else str(rendered)
        assert "/model list" in plain
        assert "[bold red]literal[/bold red] content" in plain

        widget.clear_output()
        assert not widget.display

    def test_widgets_preserve_adversarial_markup_and_backslashes(self) -> None:
        adversarial = "[A-Z] [$HOME] [ @click=app.exit]click [/unclosed C:\\"

        repl = OllamaREPL(runtime=make_mock_runtime())
        repl.runtime.settings.model.name = f"model_{adversarial}"
        repl._rag_ctx = MagicMock(rag_manager=MagicMock(current_database=adversarial))

        header = AgentHeader(repl)
        header.update_header()
        header_render = header.render()
        assert isinstance(header_render, Content)
        assert adversarial in str(header_render)
        assert all("@click" not in str(span.style) for span in header_render.spans)

        banner = WelcomeBanner(repl)
        with patch("ollama_agent.interfaces.tui.widgets.welcome._format_cwd", return_value=adversarial):
            banner.update_welcome()
        banner_render = banner.render()
        assert isinstance(banner_render, Content)
        assert adversarial in str(banner_render)
        assert all("@click" not in str(span.style) for span in banner_render.spans)

        queue_widget = PromptQueueWidget()
        queue_widget.update_queue([adversarial])
        queue_render = queue_widget.render()
        assert isinstance(queue_render, Content)
        assert adversarial in str(queue_render)
        assert all("@click" not in str(span.style) for span in queue_render.spans)

        sys_widget = SystemOutputWidget()
        sys_widget.show_output(adversarial, title=adversarial)
        out_render = sys_widget.render()
        assert isinstance(out_render, Content)
        assert str(out_render).count(adversarial) == 2
        assert all("@click" not in str(span.style) for span in out_render.spans)

        # Rich Text works even outside a running Textual App
        sys_widget.show_output(Text(adversarial, style="bold cyan"), title="ansi")
        assert adversarial in str(sys_widget.render())

        sys_widget.show_notice(Content.styled(adversarial, "yellow"))
        assert str(sys_widget.render()) == adversarial

        sys_widget.show_notice(Text(adversarial, style="yellow"))
        assert str(sys_widget.render()) == adversarial

        sys_widget.show_notice("[bold red]Safe notice[/bold red]")
        assert str(sys_widget.render()) == "Safe notice"

        user_msg = UserMessage(adversarial)
        assert str(list(user_msg.compose())[1].render()) == adversarial

        tool = ToolCallMessage(adversarial, agent_name=adversarial, summary=adversarial)
        tool_render = tool.render()
        assert isinstance(tool_render, Content)
        assert str(tool_render).count(adversarial) == 3
        assert all("@click" not in str(span.style) for span in tool_render.spans)

        outcome_tool = ApprovalOutcomeMessage(
            variant="approved",
            tool_name=adversarial,
            agent_name=adversarial,
            arg_summary=adversarial,
            outcome_label=adversarial,
        )
        assert str(outcome_tool.render()).count(adversarial) == 4

        outcome_qa = ApprovalOutcomeMessage(
            adversarial,
            variant="answered",
            agent_name=adversarial,
            question=adversarial,
        )
        assert str(outcome_qa.render()).count(adversarial) == 3

    def test_approval_outcome_requires_variant_and_drops_info(self) -> None:
        assert "info" not in _OUTCOME_STYLES
        with pytest.raises(TypeError):
            ApprovalOutcomeMessage("missing variant")  # type: ignore[call-arg]


class TestAgentResponseAndMessages(unittest.IsolatedAsyncioTestCase):
    """Async tests for AgentResponse, Markdown lifecycle, thinking throttling, and tool matching."""

    async def test_agent_response_workflow_and_thinking_animation(self) -> None:
        app = _ResponseHarnessApp(collapse_thinking=False)
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)

            agent_msg.append_thinking("Thinking step 1...")
            agent_msg.append_thinking(" step 2...")
            assert agent_msg.current_thinking is not None
            assert agent_msg.current_thinking.title == "Thinking ···"
            agent_msg._animate_thinking()
            assert agent_msg.current_thinking.title == "Thinking ·"
            agent_msg._animate_thinking()
            assert agent_msg.current_thinking.title == "Thinking · ·"
            agent_msg._animate_thinking()
            assert agent_msg.current_thinking.title == "Thinking · · ·"

            agent_msg.append_text("# Heading\nHello world")
            await pilot.pause()
            assert isinstance(agent_msg.current_text_widget, Markdown)
            assert agent_msg.current_text_widget._markdown == "# Heading\nHello world"

            agent_msg.add_tool_call("web_search", summary="textual", call_id="c1")
            agent_msg.complete_tool_call(output_len=120, call_id="c1", duration_ms=45)
            agent_msg.add_error("Network timeout")
            agent_msg.add_warning("High latency")
            agent_msg.finish_generation()

            tool_calls = list(agent_msg.query(ToolCallMessage))
            assert len(tool_calls) == 1
            rendered_tool = str(tool_calls[0].render())
            assert "✓" in rendered_tool
            assert "web_search" in rendered_tool
            assert "textual" in rendered_tool
            assert "120 chars" in rendered_tool
            assert "45ms" in rendered_tool
            assert len(agent_msg.query(".system-message")) == 2

    async def test_markdown_on_mount_preserves_first_and_premount_deltas(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)

            # Single delta followed immediately by finish_generation before mount completes
            agent_msg.append_text("First chunk")
            md1 = agent_msg.current_text_widget
            assert isinstance(md1, Markdown)
            agent_msg.finish_generation()
            await pilot.pause()
            assert md1._markdown == "First chunk"

            # Multiple deltas arriving before Markdown._on_mount finishes must not be erased
            agent_msg._reset_active_stream()
            agent_msg.append_text("Hello ")
            agent_msg.append_text("world")
            md2 = agent_msg.current_text_widget
            assert isinstance(md2, Markdown)
            agent_msg.finish_generation()
            await pilot.pause()
            assert md2._markdown == "Hello world"

    async def test_agent_response_on_unmount_stops_timers_without_updating_markdown(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_text("Part 1")
            await pilot.pause()
            md = agent_msg.current_text_widget
            assert isinstance(md, Markdown)
            # First append may flush immediately if pilot.pause() exceeded 0.1s; the immediate
            # second append always runs within _TEXT_FLUSH_INTERVAL and arms _text_update_timer.
            agent_msg.append_text(" Part 2")
            agent_msg.append_text(" Part 3")
            assert agent_msg._text_update_timer is not None

            with patch.object(md, "update") as mock_update:
                await agent_msg.remove()
                await pilot.pause()
                mock_update.assert_not_called()
            assert agent_msg._text_update_timer is None

    async def test_thinking_skips_updates_while_collapsed_and_flushes_on_expand(self) -> None:
        app = _ResponseHarnessApp(collapse_thinking=True)
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_thinking("Chunk A ")
            thinking = agent_msg.current_thinking
            thinking_text = agent_msg.current_thinking_text
            assert isinstance(thinking, Collapsible)
            assert isinstance(thinking_text, Static)
            assert thinking.collapsed

            with patch.object(thinking_text, "update", wraps=thinking_text.update) as spy_update:
                agent_msg.append_thinking("Chunk B")
                agent_msg.append_thinking(" Chunk C")
                await pilot.pause()
                spy_update.assert_not_called()

            # Even after moving on to answer text, expanding the collapsed block renders full thinking
            agent_msg.append_text("Final answer")
            await pilot.pause()
            thinking.collapsed = False
            await pilot.pause()
            assert str(thinking_text.render()) == "Chunk A Chunk B Chunk C"

    async def test_tool_call_live_lifecycle_parallel_matching_and_orphan(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)

            fast = agent_msg.add_tool_call("read_file", agent="researcher", summary="app.py", call_id="c-fast")
            await pilot.pause()
            assert fast._status == "running"
            assert fast._spinner_timer is not None
            assert _SPINNER_FRAMES[fast._frame] in str(fast.render())

            fast.complete(output_len=128, duration_ms=42, is_error=False)
            assert fast._status == "ok"
            assert fast._spinner_timer is None
            assert "42ms" in str(fast.render())

            slow = agent_msg.add_tool_call("execute", summary="pytest", call_id="c-slow")
            await pilot.pause()
            slow.complete(output_len=512, duration_ms=1500, is_error=False)
            assert "1.5s" in str(slow.render())

            failed = agent_msg.add_tool_call("execute", summary="false", call_id="c-err")
            await pilot.pause()
            failed.complete(output_len=19, duration_ms=12, is_error=True)
            assert failed._status == "error"
            assert "✗" in str(failed.render())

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
            assert outer._status == "running"
            assert outer._spinner_timer is not None

            orphan = agent_msg.complete_tool_call(
                output_len=88,
                agent="helper",
                name="grep",
                call_id="orphan-1",
                duration_ms=1500,
            )
            await pilot.pause()
            assert orphan is not outer
            assert outer._status == "running"

            agent_msg.finish_generation(preserve_active=True)
            assert outer._spinner_timer is None
            resumed = agent_msg.add_tool_call("task", summary="audit codebase", call_id="outer-1")
            await pilot.pause()
            assert resumed is outer
            assert outer._spinner_timer is not None

            agent_msg.finish_generation()
            assert outer._spinner_timer is None
            assert agent_msg._active_tools == []

    async def test_pre_mount_tool_stop_never_leaks_spinner(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            pre_mount_tool = agent_msg.add_tool_call("read_file", summary="a.py", call_id="c-early")
            agent_msg.finish_generation()
            await pilot.pause()
            assert pre_mount_tool._status == "stopped"
            assert pre_mount_tool._spinner_timer is None
            assert "•" in str(pre_mount_tool.render())

    async def test_consume_pending_approval_prefers_call_id_over_name(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            agent_msg.add_approval_outcome(
                variant="approved",
                tool_name="execute",
                arg_summary="cmd 1",
                outcome_label="Approved",
                call_id="call-1",
            )
            agent_msg.add_approval_outcome(
                variant="edited",
                tool_name="execute",
                arg_summary="cmd 2",
                outcome_label="Edited",
                call_id="call-2",
            )
            await pilot.pause()

            # Out-of-order execution of call-2 must claim call-2's "Edited" badge, not call-1's "Approved"
            tc2 = agent_msg.add_tool_call("execute", summary="cmd 2", call_id="call-2")
            tc1 = agent_msg.add_tool_call("execute", summary="cmd 1", call_id="call-1")
            await pilot.pause()

            assert tc2.approval_variant == "edited"
            assert tc2.approval_tag == "Edited"
            assert tc1.approval_variant == "approved"
            assert tc1.approval_tag == "Approved"
            assert list(agent_msg.query(ApprovalOutcomeMessage)) == []

    async def test_thinking_elapsed_duration_and_after_activity_spacing(self) -> None:
        plain_app = _ResponseHarnessApp()
        async with plain_app.run_test():
            plain_msg = plain_app.query_one(AgentResponse)
            plain_msg.append_text("Direct answer")
            assert isinstance(plain_msg.current_text_widget, Markdown)
            assert not plain_msg.current_text_widget.has_class("after-activity")

        app = _ResponseHarnessApp()
        async with app.run_test():
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_thinking("Analyzing request")
            thinking = agent_msg.current_thinking
            assert isinstance(thinking, Collapsible)
            assert thinking.has_class("thinking-active")

            agent_msg._thinking_started = time.monotonic() - 1.4
            agent_msg.append_text("Final answer")
            assert not thinking.has_class("thinking-active")
            assert thinking.title.startswith("Thought process · 1.")
            assert isinstance(agent_msg.current_text_widget, Markdown)
            assert agent_msg.current_text_widget.has_class("after-activity")

            agent_msg.append_thinking("Quick check")
            brief = agent_msg.current_thinking
            assert isinstance(brief, Collapsible)
            agent_msg._thinking_started = time.monotonic() - 0.01
            agent_msg.finish_generation()
            assert brief.title == "Thought process"

    async def test_thinking_after_text_flushes_text_first(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test():
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_text("First text block")
            agent_msg.append_text(" continued")
            with patch.object(agent_msg, "flush_text", wraps=agent_msg.flush_text) as mock_flush:
                agent_msg.append_thinking("Second thinking block")
                mock_flush.assert_called_once()
            assert agent_msg.current_text_widget is None
            assert agent_msg.current_thinking is not None

    async def test_agent_response_preserves_adversarial_markup_in_error_warning_and_thinking(self) -> None:
        adversarial = "[A-Z] [$HOME] [ @click=app.exit]click [/unclosed C:\\"
        app = _ResponseHarnessApp(collapse_thinking=False)
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_thinking(adversarial)
            agent_msg.flush_thinking()
            thinking_text = agent_msg.current_thinking_text
            assert isinstance(thinking_text, Static)
            assert str(thinking_text.render()) == adversarial

            agent_msg.add_error(adversarial)
            agent_msg.add_warning(adversarial)
            await pilot.pause()
            sys_msgs = list(agent_msg.query(".system-message"))
            assert len(sys_msgs) == 2
            for widget in sys_msgs:
                assert isinstance(widget, Static)
                rendered = widget.render()
                assert isinstance(rendered, Content)
                assert adversarial in str(rendered)
                assert all("@click" not in str(span.style) for span in rendered.spans)

    async def test_pre_mount_pause_on_approval_does_not_start_spinner_until_resumed(self) -> None:
        app = _ResponseHarnessApp()
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            tool = agent_msg.add_tool_call("task", summary="work", call_id="c-pause")
            agent_msg.finish_generation(preserve_active=True)
            await pilot.pause()

            assert tool._status == "running"
            assert tool._spinner_paused
            assert tool._spinner_timer is None

            resumed = agent_msg.add_tool_call("task", summary="work", call_id="c-pause")
            await pilot.pause()
            assert resumed is tool
            assert not tool._spinner_paused
            assert tool._spinner_timer is not None

    async def test_on_unmount_clears_state_and_detached_markdown_never_updates(self) -> None:
        app = _ResponseHarnessApp(collapse_thinking=False)
        async with app.run_test() as pilot:
            agent_msg = app.query_one(AgentResponse)
            agent_msg.append_thinking("thought")
            agent_msg.append_text("First")
            await pilot.pause()
            md = agent_msg.current_text_widget
            assert isinstance(md, Markdown)
            agent_msg.append_text(" Second")

            await agent_msg.remove()
            await pilot.pause()

            assert not agent_msg._text_dirty
            assert agent_msg.current_text_widget is None
            assert agent_msg.current_thinking is None
            assert agent_msg.current_thinking_text is None
            assert not md.is_attached

            # Even if a deferred flush or manual flush runs against a detached Markdown whose
            # is_mounted flag remains True, widget.update must NOT be invoked.
            agent_msg.current_text_widget = md
            agent_msg._text_dirty = True
            agent_msg._deferred_markdown[md] = "stale"
            with patch.object(md, "update") as mock_update:
                agent_msg._flush_deferred_markdown(md)
                agent_msg.flush_text()
                mock_update.assert_not_called()


class TestReplInput(unittest.IsolatedAsyncioTestCase):
    """Tests for ReplInput history merging, multiline wrapping, paste, and keys."""

    def test_history_navigation_and_deduplication(self) -> None:
        inp = ReplInput()
        inp.add_history_entry("first message")
        inp.add_history_entry("second message")
        inp.add_history_entry("second message")
        assert inp._history == ["first message", "second message"]

        handled = inp._handle_history_key(events.Key("up", "up"))
        assert handled
        assert inp.text == "second message"
        handled = inp._handle_history_key(events.Key("up", "up"))
        assert handled
        assert inp.text == "first message"
        handled = inp._handle_history_key(events.Key("down", "down"))
        assert handled
        assert inp.text == "second message"

    async def test_multiline_wrapping_backslash_continuation_and_history_cursor(self) -> None:
        app = _InputHarnessApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test(size=(30, 20)) as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.add_history_entry("line one\nline two longer")

                # Explicit newlines adjust height
                inp.text = "line 1\nline 2\nline 3"
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 3

                # Soft-wrapped single long line expands height via wrapped_document.height
                inp.text = "a" * 80
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value > 1

                # Reset returns height to 1
                inp.text = ""
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 1

                # Backslash continuation inserts newline
                inp.text = "SELECT * FROM test \\"
                inp.action_cursor_line_end()
                inp.on_key(events.Key("enter", "\r"))
                await pilot.pause()
                assert inp.text == "SELECT * FROM test \n"
                assert inp.styles.height is not None
                assert inp.styles.height.value == 2

                # Multiline up navigation vs history trigger
                inp.text = "first line\nsecond line"
                await pilot.pause()
                inp.cursor_location = (1, 0)
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert not handled
                inp.cursor_location = (0, 5)
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert handled
                assert inp.cursor_location == (0, 0)
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert handled
                assert inp.text == "line one\nline two longer"
                assert inp.cursor_location == (1, len("line two longer"))

    async def test_native_paste_replaces_active_selection(self) -> None:
        app = _InputHarnessApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test() as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.text = "hello world"
                inp.selection = Selection((0, 6), (0, 11))
                with patch.object(App, "clipboard", new_callable=lambda: property(lambda _self: "textual")):
                    inp.action_paste()
                await pilot.pause()
                assert inp.text == "hello textual"

    async def test_load_history_merges_without_overwriting_recent_entries_or_draft(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_load() -> list[str]:
            started.set()
            release.wait(timeout=2.0)
            return ["db old 1", "db old 2"]

        app = _InputHarnessApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", side_effect=slow_load):
            async with app.run_test() as pilot:
                await asyncio.to_thread(started.wait, 2.0)
                inp = app.query_one(ReplInput)
                inp.add_history_entry("recent prompt")
                inp.text = "in progress draft"
                # User navigates up to "recent prompt", saving draft in _temp_input
                inp._handle_history_key(events.Key("up", "up"))
                assert inp._temp_input == "in progress draft"
                assert inp._history_index == 0

                release.set()
                await pilot.pause()
                await asyncio.sleep(0.02)
                await pilot.pause()

                assert inp._history == ["db old 1", "db old 2", "recent prompt"]
                assert inp._history_index == 2
                assert inp._temp_input == "in progress draft"

    async def test_load_history_handles_history_error(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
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
                inp = app.query_one(ReplInput)
                mock_notice.assert_called_once()
                assert "Prompt history unavailable" in str(mock_notice.call_args[0][0])
                assert inp._history == []

    def test_paste_bindings_localize_dynamically_at_instantiation(self) -> None:
        try:
            set_locale("es")
            inp = ReplInput()
            expected = _("Paste")
            assert expected != "Paste"
            for key in ("ctrl+v", "super+v", "shift+insert"):
                bindings = inp._bindings.key_to_bindings[key]
                assert len(bindings) == 1
                assert bindings[0].action == "paste"
                assert bindings[0].description == expected
            # Inherited TextArea bindings remain intact
            assert "up" in inp._bindings.key_to_bindings
        finally:
            set_locale("en")

    def test_add_history_entry_resets_cursor_and_draft_for_slash_commands(self) -> None:
        inp = ReplInput()
        inp.add_history_entry("first prompt")
        inp.add_history_entry("second prompt")
        inp.text = "in progress draft"
        inp._handle_history_key(events.Key("up", "up"))
        inp._handle_history_key(events.Key("up", "up"))
        assert inp._history_index == 0
        assert inp._temp_input == "in progress draft"

        inp.add_history_entry("/model list")
        assert inp._history == ["first prompt", "second prompt"]
        assert inp._history_index == 2
        assert inp._temp_input == ""

        inp.text = ""
        inp._handle_history_key(events.Key("up", "up"))
        assert inp.text == "second prompt"

    async def test_on_resize_updates_height_after_refresh(self) -> None:
        app = _InputHarnessApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test(size=(80, 20)) as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.text = "a" * 50
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 1

                await pilot.resize_terminal(20, 20)
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value > 1

                await pilot.resize_terminal(80, 20)
                await pilot.pause()
                assert inp.styles.height is not None
                assert inp.styles.height.value == 1

    async def test_soft_wrapped_visual_row_history_navigation(self) -> None:
        app = _InputHarnessApp()
        with patch("ollama_agent.interfaces.tui.widgets.input.load_past_user_prompts", return_value=[]):
            async with app.run_test(size=(20, 20)) as pilot:
                await pilot.pause()
                inp = app.query_one(ReplInput)
                inp.add_history_entry("older prompt")
                long_line = "a" * 50
                inp.text = long_line
                await pilot.pause()
                assert inp.document.line_count == 1
                assert inp.wrapped_document.height > 1

                # Cursor on last visual row: Up moves visually instead of jumping to history
                inp.move_cursor_to_end()
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert not handled
                assert inp.text == long_line

                # Cursor on first visual row after col 0: first Up goes to line start, second recalls history
                inp.cursor_location = (0, 5)
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert handled
                assert inp.cursor_location == (0, 0)
                assert inp.text == long_line
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert handled
                assert inp.text == "older prompt"

                # Put a long line into history and test Down on wrapped visual rows
                inp.add_history_entry(long_line)
                inp.text = "draft"
                handled = inp._handle_history_key(events.Key("up", "up"))
                assert handled
                assert inp.text == long_line
                await pilot.pause()

                # Cursor on first visual row: Down moves visually instead of advancing history
                inp.cursor_location = (0, 5)
                handled = inp._handle_history_key(events.Key("down", "down"))
                assert not handled
                assert inp.text == long_line

                # Cursor on last visual row before end: first Down moves to end, second restores draft
                inp.cursor_location = (0, len(long_line) - 2)
                assert inp.wrapped_document.location_to_offset(inp.cursor_location).y == inp.wrapped_document.height - 1
                handled = inp._handle_history_key(events.Key("down", "down"))
                assert handled
                assert inp.cursor_location == inp.document.end
                assert inp.text == long_line
                handled = inp._handle_history_key(events.Key("down", "down"))
                assert handled
                assert inp.text == "draft"


class TestRendererAndMainScreen(unittest.IsolatedAsyncioTestCase):
    """Tests for _TUIStreamingRenderer auto-scroll and MainScreen detached-widget guard."""

    async def test_streaming_renderer_events(self) -> None:
        app = OllamaAgentApp(make_mock_repl())
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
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
            assert len(agent_msg.query(".system-message")) == 2

    async def test_streaming_renderer_auto_scroll_pauses_on_scroll_up_and_resumes_at_bottom(self) -> None:
        app = _ScrollHarnessApp()
        async with app.run_test(size=(80, 20)) as pilot:
            scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = app.query_one(AgentResponse)
            await pilot.pause()
            scroll.scroll_end(animate=False, immediate=True)
            await pilot.pause()

            renderer = _TUIStreamingRenderer(app, scroll, agent_msg)
            try:
                assert renderer._auto_scroll
                bottom_y = scroll.scroll_y
                assert bottom_y > 0

                # User scrolls up 2 lines between timer ticks: _do_scroll must pause instead of fighting!
                scroll.scroll_relative(y=-2, animate=False, immediate=True)
                scrolled_up_y = scroll.scroll_y
                assert scrolled_up_y < bottom_y

                renderer._do_scroll()
                assert not renderer._auto_scroll
                assert scroll.scroll_y == scrolled_up_y

                # Even as new text arrives, auto-scroll stays paused
                renderer.on_text_delta({"type": "text_delta", "content": "More streaming output\n" * 5})
                renderer._do_scroll()
                assert not renderer._auto_scroll
                assert scroll.scroll_y == scrolled_up_y

                # Scrolling down partially does NOT re-enable auto-scroll
                scroll.scroll_relative(y=1, animate=False, immediate=True)
                renderer._do_scroll()
                assert not renderer._auto_scroll

                # Scrolling back to the exact bottom re-enables auto-scroll
                scroll.scroll_end(animate=False, immediate=True)
                renderer._do_scroll()
                assert renderer._auto_scroll
            finally:
                renderer.close()

    def test_main_screen_forward_event_resets_selection_state_and_auto_scroll(self) -> None:
        screen = MainScreen()
        screen._select_state = MagicMock(end=None)
        screen._selecting = True
        with (
            patch(
                "textual.screen.Screen._forward_event",
                side_effect=AttributeError("'NoneType' object has no attribute 'region'"),
            ),
            patch.object(screen, "_stop_auto_scroll") as mock_stop,
            self.assertLogs("ollama_agent.interfaces.tui.screens", level="WARNING") as logs,
        ):
            screen._forward_event(MagicMock())
            assert screen._select_state is None
            assert not screen._selecting
            assert mock_stop.called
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

    async def test_system_output_caps_height_at_80x24_keeping_input_and_footer_visible(self) -> None:
        app = OllamaAgentApp(OllamaREPL(runtime=make_mock_runtime()))
        async with app.run_test(size=(80, 24)) as pilot:
            sys_out = app.query_one(SystemOutputWidget)
            input_container = app.query_one("#input-container")
            footer = app.query_one(AgentFooter)

            tall_content = "\n".join(f"row {i}" for i in range(60))
            app.show_system_output(tall_content, title="/mcp list")
            await pilot.pause()

            assert sys_out.display
            assert sys_out.outer_size.height <= 12
            assert input_container.region.bottom < 24
            assert footer.region.bottom == 24

            q = app.query_one(PromptQueueWidget)
            for i in range(4):
                app.prompt_queue.append(f"Item {i}")
            app.update_queue_ui()
            await pilot.pause()
            assert q.outer_size.height >= 7
