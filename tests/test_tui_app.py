"""Headless integration tests for OllamaAgentApp, OllamaREPL, and slash commands."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import make_mock_runtime
from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console
from textual import events
from textual.containers import ScrollableContainer
from textual.widgets import Static

from ollama_agent.i18n import _, set_locale
from ollama_agent.interfaces.clipboard import ClipboardError
from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.commands import _split_command_line, run_slash_command
from ollama_agent.interfaces.tui.renderer import _TUIStreamingRenderer
from ollama_agent.interfaces.tui.widgets import (
    AgentFooter,
    AgentHeader,
    AgentResponse,
    ApprovalPanel,
    ReplInput,
    SystemOutputWidget,
    UserMessage,
    WelcomeBanner,
)
from ollama_agent.interfaces.tui.widgets.messages import ApprovalOutcomeMessage
from ollama_agent.rag import RAGError
from ollama_agent.settings.config import HITLSettings, Settings
from ollama_agent.tasks.commands import apply_task_settings
from ollama_agent.tasks.manager import Task


class TestOllamaAgentAppIntegration(unittest.IsolatedAsyncioTestCase):
    """Headless Pilot tests for OllamaAgentApp composition, commands, clipboard, and cancellation."""

    async def test_app_mode_ui_and_layout_alignment_wide_and_narrow(self) -> None:
        for size in ((180, 40), (80, 30)):
            width, _height = size
            with self.subTest(size=size):
                repl = OllamaREPL(runtime=make_mock_runtime())
                app = OllamaAgentApp(repl)
                async with app.run_test(size=size) as pilot:
                    header = app.query_one(AgentHeader)
                    footer = app.query_one(AgentFooter)
                    prompt_char = app.query_one("#prompt-char")
                    input_container = app.query_one("#input-container")

                    repl.runtime.yolo_mode = True
                    app.update_mode_ui()
                    assert prompt_char.styles.color.hex == "#F87171"
                    assert input_container.has_class("yolo-mode")

                    repl.runtime.yolo_mode = False
                    app.update_mode_ui()
                    assert prompt_char.styles.color.hex == "#38BDF8"
                    assert not input_container.has_class("yolo-mode")

                    chat_scroll, agent_msg = app.mount_turn_widgets("Check layout alignment")
                    agent_msg.append_text("Agent response on the left.")
                    await pilot.pause()

                    user_msg = chat_scroll.query_one(UserMessage)
                    assert header.region.x == 0
                    assert header.region.width == width
                    assert header.styles.text_align == "center"
                    assert footer.region.x == 0
                    assert footer.region.width == width
                    assert footer.styles.text_align == "center"
                    assert user_msg.region.width == chat_scroll.content_region.width
                    assert user_msg.query_one(".user-role").styles.text_align == "right"
                    assert user_msg.query_one(".user-content").styles.text_align == "right"
                    assert agent_msg.region.x == 2
                    expected_input_width = (
                        width - input_container.styles.margin.left - input_container.styles.margin.right
                    )
                    assert input_container.region.x == input_container.styles.margin.left
                    assert input_container.region.width == expected_input_width

    async def test_slash_commands_dispatch_and_welcome_transitions(self) -> None:
        runtime = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            sys_out = app.query_one(SystemOutputWidget)
            assert welcome.display
            assert not chat_scroll.display

            # 1. /clear and /new start fresh sessions, reset approvals, and restore WelcomeBanner
            runtime.auto_approved_tools.add("write_file")
            app.mount_turn_widgets("First turn")
            await pilot.pause()
            assert not welcome.display
            assert chat_scroll.display

            with patch("ollama_agent.interfaces.tui.repl.new_session", return_value="newsess12345678") as mock_new:
                await run_slash_command(app, "/clear")
                await pilot.pause()
                mock_new.assert_called_once()
                assert runtime.thread_id == "newsess12345678"
                assert welcome.display
                assert not chat_scroll.display
                assert list(chat_scroll.query(UserMessage)) == []

            app.mount_turn_widgets("Second turn")
            await pilot.pause()
            await run_slash_command(app, "/new")
            await pilot.pause()
            runtime.reset_session_approvals.assert_called_once()
            assert runtime.auto_approved_tools == set()
            assert welcome.display

            # 2. Unknown command displays notice in SystemOutputWidget
            await run_slash_command(app, "/unknown-cmd")
            assert sys_out.display
            assert "Unknown command" in str(sys_out.render())
            assert list(chat_scroll.query(".system-message")) == []

            # 3. Direct TUI-only /yolo toggles without ANSI capture roundtrip
            await run_slash_command(app, "/yolo")
            assert runtime.yolo_mode
            assert "YOLO mode is now on" in str(sys_out.render())

    async def test_model_effort_and_rag_commands_refresh_welcome(self) -> None:
        runtime = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        def _set_model(args: list[str]) -> None:
            runtime.settings.model.name = args[-1]

        def _set_effort(args: list[str]) -> None:
            runtime.settings.model.reasoning_effort = args[-1]

        def _load_rag(args: list[str]) -> None:
            repl._rag_ctx = MagicMock(rag_manager=MagicMock(current_database=args[-1]))

        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            with patch.object(
                repl,
                "get_commands",
                return_value={"/model": _set_model, "/effort": _set_effort, "/rag": _load_rag},
            ):
                await run_slash_command(app, "/model set llama3.2:latest")
                await pilot.pause()
                assert "llama3.2:latest" in str(welcome.render())

                await run_slash_command(app, "/effort low")
                await pilot.pause()
                assert "low" in str(welcome.render())

                await run_slash_command(app, "/rag load docs_db")
                await pilot.pause()
                assert "docs_db" in str(welcome.render())

    async def test_session_resume_skips_pinned_skills_and_restores_interrupts(self) -> None:
        runtime = make_mock_runtime()
        runtime.auto_approved_tools.add("execute")
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        pinned_msg = HumanMessage(
            content='<skill name="skill-creator">Body</skill>',
            additional_kwargs={
                "lc_source": "pinned_skill",
                "skill": {"name": "skill-creator", "path": "/system_skills/skill-creator/SKILL.md"},
            },
        )
        pending_intr = SimpleNamespace(
            id="intr-resumed",
            value={
                "action_requests": [{"name": "delete", "args": {"file_path": "/old.txt"}}],
                "review_configs": [{"action_name": "delete", "allowed_decisions": ["approve", "edit", "reject"]}],
            },
        )

        async with app.run_test() as pilot:
            welcome = app.query_one(WelcomeBanner)
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            sys_out = app.query_one(SystemOutputWidget)

            runtime.get_thread_messages = AsyncMock(
                return_value=[HumanMessage(content="Real user question"), pinned_msg, AIMessage(content="Real reply")]
            )
            runtime.count_effective_tokens = AsyncMock(return_value=42)
            runtime.get_pending_interrupts = AsyncMock(return_value=(pending_intr,))

            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess99999999"):
                await run_slash_command(app, "/session resume sess99999999")
                await pilot.pause()

            runtime.reset_session_approvals.assert_called_once()
            assert runtime.auto_approved_tools == set()
            assert runtime.last_context_tokens == 42
            user_widgets = list(chat_scroll.query(UserMessage))
            ai_widgets = list(chat_scroll.query(AgentResponse))
            assert len(user_widgets) == 1
            assert user_widgets[0].text == "Real user question"
            assert len(ai_widgets) == 2  # history reply + pending interrupt container
            assert ai_widgets[0].initial_text == "Real reply"
            assert "Resumed session" in str(sys_out.render())
            assert app.is_approval_pending
            assert not welcome.display
            panel = app.query_one(ApprovalPanel)
            assert panel.display
            assert "delete" in str(panel.query_one("#approval-header", Static).render())

            # Resuming an empty session with no interrupts restores WelcomeBanner
            app.dismiss_approval()
            runtime.get_thread_messages = AsyncMock(return_value=[])
            runtime.get_pending_interrupts = AsyncMock(return_value=())
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="sess-empty"):
                await run_slash_command(app, "/session resume sess-empty")
                await pilot.pause()
            assert welcome.display
            assert not chat_scroll.display

    async def test_session_delete_checks_exact_returned_id_not_prefix_or_checkmark(self) -> None:
        runtime = make_mock_runtime(thread_id="abcd1234-active")
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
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

            # 1. Deleting a DIFFERENT session whose prefix overlaps current thread must NOT reset current session!
            def delete_other(_args: list[str]) -> str:
                return "abcd1234-other"

            with patch.object(repl, "get_commands", return_value={"/session": delete_other}):
                await run_slash_command(app, "/session delete abcd1234")
                await pilot.pause()
            assert runtime.thread_id == "abcd1234-active"
            assert app.is_approval_pending
            assert panel.display
            assert len(chat_scroll.children) == 2

            # 2. Deleting the EXACT active thread ID resets session and dismisses approval
            def delete_current(_args: list[str]) -> str:
                return "abcd1234-active"

            with patch.object(repl, "get_commands", return_value={"/session": delete_current}):
                await run_slash_command(app, "/session delete abcd1234-active")
                await pilot.pause()
            assert runtime.thread_id != "abcd1234-active"
            assert not app.is_approval_pending
            assert not panel.display
            assert not panel.is_active
            assert len(chat_scroll.children) == 0

    async def test_concurrent_repl_commands_use_isolated_consoles(self) -> None:
        runtime = make_mock_runtime()
        repl = OllamaREPL(runtime=runtime)
        orig_width = repl.console.width
        app = OllamaAgentApp(repl)

        gate_a = asyncio.Event()
        seen_consoles: list[Console] = []

        def build_commands(console: Console | None = None) -> dict[str, object]:
            target = console or repl.console
            seen_consoles.append(target)

            async def slow_a(_args: list[str]) -> None:
                target.print("OUTPUT_FROM_A")
                await gate_a.wait()
                target.print("END_A")

            async def fast_b(_args: list[str]) -> None:
                target.print("OUTPUT_FROM_B")
                gate_a.set()

            return {"/model": slow_a, "/agents": fast_b}

        async with app.run_test():
            with patch.object(repl, "get_commands", side_effect=build_commands):
                outputs: list[tuple[str, str]] = []
                orig_show = app.show_system_output

                def record_show(content: object, title: str | None = None) -> None:
                    outputs.append((title or "", str(content)))
                    orig_show(content, title=title)  # type: ignore[arg-type]

                with patch.object(app, "show_system_output", side_effect=record_show):
                    await asyncio.gather(
                        run_slash_command(app, "/model list"),
                        run_slash_command(app, "/agents list"),
                    )

            assert len(seen_consoles) == 2
            assert seen_consoles[0] is not seen_consoles[1]
            assert seen_consoles[0] is not repl.console
            assert repl.console.width == orig_width
            by_title = dict(outputs)
            assert "OUTPUT_FROM_A" in by_title["/model list"]
            assert "OUTPUT_FROM_B" not in by_title["/model list"]
            assert "OUTPUT_FROM_B" in by_title["/agents list"]
            assert "OUTPUT_FROM_A" not in by_title["/agents list"]

    async def test_creator_commands_use_shared_prompts_without_double_slot_management(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test():
            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/task create my-new-task")
                mock_stream.assert_awaited_once()
                assert "task-creator" in mock_stream.call_args.args[0]
                assert "my-new-task" in mock_stream.call_args.args[0]
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("task-creator",)
                assert mock_stream.call_args.kwargs["manage_generation_slot"] is False

            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/skill create git-commit-helper")
                mock_stream.assert_awaited_once()
                assert "skill-creator" in mock_stream.call_args.args[0]
                assert "git-commit-helper" in mock_stream.call_args.args[0]
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("skill-creator",)
                assert mock_stream.call_args.kwargs["manage_generation_slot"] is False

    async def test_task_run_leading_var_unknown_flags_restore_and_no_parallel_drain(self) -> None:
        runtime = make_mock_runtime(settings=Settings())
        runtime.settings.model.name = "chat-model"
        runtime.settings.model.reasoning_effort = "medium"
        repl = OllamaREPL(runtime=runtime)
        task = Task(
            title="Deploy",
            prompt="Deploy {{ env }} mode={{ mode }}",
            model="task-model",
            reasoning_effort="high",
        )
        repl.task_ctx.task_manager.save("deploy", task, overwrite=True)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            # 1. Unknown flag is rejected cleanly with usage notice
            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/task run deploy --bogus")
                mock_stream.assert_not_called()
                sys_out = app.query_one(SystemOutputWidget)
                assert sys_out.display
                assert "--bogus" in str(sys_out.render())

            # 2. Invalid variable assignment shows notice
            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/task run deploy invalid_var")
                mock_stream.assert_not_called()
                assert "invalid_var" in str(app.query_one(SystemOutputWidget).render())

            # 3. Leading --var resolves target_id="deploy" AND never double-drains queue in parallel
            active_streams = 0
            max_concurrent = 0
            models_seen: list[tuple[str, str]] = []

            async def fake_stream_events(rt: object, prompt: object, _renderer: object, **_kw: object) -> None:
                nonlocal active_streams, max_concurrent
                active_streams += 1
                max_concurrent = max(max_concurrent, active_streams)
                models_seen.append((str(prompt), rt.settings.model.name))  # type: ignore[attr-defined]
                await asyncio.sleep(0.01)
                active_streams -= 1

            app.prompt_queue.append("Next queued prompt")
            app.update_queue_ui()

            with (
                patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=fake_stream_events),
                patch("ollama_agent.interfaces.tui.commands.apply_task_settings", wraps=apply_task_settings) as mock_ap,
            ):
                await run_slash_command(app, "/task run --var env=prod deploy mode=strict -y")
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()

            mock_ap.assert_called_once()
            assert max_concurrent == 1
            assert models_seen == [
                ("Deploy prod mode=strict", "task-model"),
                ("Next queued prompt", "chat-model"),
            ]
            assert runtime.settings.model.name == "chat-model"
            assert runtime.settings.model.reasoning_effort == "medium"
            assert not runtime.yolo_mode
            assert len(app.prompt_queue) == 0

    async def test_task_run_hitl_cancel_runs_cleanup_before_focus_and_queue_release(self) -> None:
        runtime = make_mock_runtime(settings=Settings())
        runtime.settings.model.name = "base-model:latest"
        runtime.settings.model.reasoning_effort = "low"
        repl = OllamaREPL(runtime=runtime)
        repl.task_ctx.task_manager.save(
            "deploy",
            Task(title="Deploy", prompt="Run deploy", model="task-model:70b", reasoning_effort="high"),
            overwrite=True,
        )
        app = OllamaAgentApp(repl)

        async def fake_stream_events(rt: object, _prompt: object, renderer: object, **_kw: object) -> None:
            intr = SimpleNamespace(
                id="intr-deploy",
                value={"action_requests": [{"name": "execute", "args": {"command": "deploy.sh"}}]},
            )
            await renderer.handle_interrupt({"interrupts": [intr]}, rt)  # type: ignore[attr-defined]

        async with app.run_test() as pilot:
            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=fake_stream_events):
                await run_slash_command(app, "/task run deploy")
                await pilot.pause()

            assert app.is_approval_pending
            assert runtime.settings.model.name == "task-model:70b"

            # Verify cleanup runs BEFORE ReplInput focus and BEFORE releasing is_approval_pending!
            events_order: list[str] = []
            orig_reload = runtime.reload

            async def tracked_reload() -> None:
                assert app.is_approval_pending
                events_order.append("cleanup_reload")
                await orig_reload()

            runtime.reload = AsyncMock(side_effect=tracked_reload)
            inp = app.query_one(ReplInput)
            orig_focus = inp.focus

            def tracked_focus(*a: object, **kw: object) -> object:
                events_order.append("focus_input")
                return orig_focus(*a, **kw)  # type: ignore[arg-type]

            with patch.object(inp, "focus", side_effect=tracked_focus):
                app.action_cancel_generation()
                await pilot.pause()

            assert events_order == ["cleanup_reload", "focus_input"]
            assert not app.is_approval_pending
            assert runtime.settings.model.name == "base-model:latest"
            assert runtime.settings.model.reasoning_effort == "low"
            outcomes = list(app.query_one("#chat-scroll").query(ApprovalOutcomeMessage))
            assert len(outcomes) == 1
            assert "Cancelled" in str(outcomes[0].render())

    async def test_escape_and_ctrl_c_cancel_running_immediate_async_worker(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        started = asyncio.Event()
        cancelled = False

        async def slow_mcp(_args: list[str]) -> None:
            nonlocal cancelled
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled = True
                raise

        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            with (
                patch.object(repl, "get_commands", return_value={"/mcp": slow_mcp}),
                patch.object(app, "exit") as mock_exit,
            ):
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/mcp list"))
                await asyncio.wait_for(started.wait(), timeout=2.0)

                # Ctrl+C while immediate command is running must cancel worker, NOT exit!
                app.action_cancel_or_quit()
                await pilot.pause()
                mock_exit.assert_not_called()
                assert cancelled

    async def test_interrupt_while_generating_preserves_queue_cleared_notice(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        started = asyncio.Event()

        async def slow_stream(_rt: object, _prompt: object, _renderer: object, **_kw: object) -> None:
            started.set()
            await asyncio.sleep(10)

        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=slow_stream):
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "Long prompt"))
                await asyncio.wait_for(started.wait(), timeout=2.0)
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "Queued prompt"))
                assert len(app.prompt_queue) == 1

                app.action_cancel_generation()
                await pilot.pause()

            sys_out = app.query_one(SystemOutputWidget)
            assert sys_out.display
            notice = str(sys_out.render())
            assert "Execution interrupted by user." in notice
            assert "Prompt queue cleared." in notice
            assert len(app.prompt_queue) == 0

    async def test_escape_dismisses_system_output_first_and_prompt_submit_dismisses_it(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test() as pilot:
            sys_out = app.query_one(SystemOutputWidget)
            inp = app.query_one(ReplInput)
            mock_worker = MagicMock(is_running=True)
            app._is_generating = True
            app._current_worker = mock_worker

            app.show_system_output("Models list...", title="/model list")
            assert sys_out.display

            # First Escape dismisses system output without cancelling worker
            app.action_cancel_generation()
            assert not sys_out.display
            mock_worker.cancel.assert_not_called()

            # Second Escape cancels worker
            app.action_cancel_generation()
            mock_worker.cancel.assert_called_once()

            # Submitting a new prompt dismisses visible system notice
            app._is_generating = False
            app._current_worker = None
            app.show_system_notice("Old notice")
            with patch.object(app, "run_stream", new_callable=AsyncMock):
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "Hello"))
                await pilot.pause()
            assert not sys_out.display

    async def test_async_clipboard_selection_silent_on_error_and_empty_clipboard_no_stale_fallback(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            await chat_scroll.mount(UserMessage("Selectable text"))
            await pilot.pause()

            # 1. Explicit copy runs async worker and warns on ClipboardError
            with (
                patch(
                    "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async",
                    new_callable=AsyncMock,
                    side_effect=ClipboardError("no xclip"),
                ) as mock_copy,
                patch.object(app, "notify") as mock_notify,
            ):
                app.copy_to_clipboard("explicit copy")
                await pilot.pause()
                mock_copy.assert_awaited_once_with("explicit copy")
                mock_notify.assert_called_once()
                assert "no xclip" in mock_notify.call_args[0][0]

            # 2. Mouse text selection does NOT pop a warning toast when system clipboard is unavailable
            app.screen.text_select_all()
            with (
                patch(
                    "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async",
                    new_callable=AsyncMock,
                    side_effect=ClipboardError("headless SSH"),
                ) as mock_copy,
                patch.object(app, "notify") as mock_notify,
            ):
                app.on_text_selected(events.TextSelected())
                await pilot.pause()
                mock_copy.assert_awaited_once()
                mock_notify.assert_not_called()

            # 3. Empty string from system clipboard returns "" instead of stale super().clipboard
            app._clipboard = "stale internal value"
            with patch("ollama_agent.interfaces.tui.app.get_system_clipboard", return_value=""):
                assert app.clipboard == ""
            with patch(
                "ollama_agent.interfaces.tui.app.get_system_clipboard",
                side_effect=ClipboardError("no paste tool"),
            ):
                assert app.clipboard == "stale internal value"

    async def test_bindings_localize_dynamically_and_ctrl_c_dispatches_cancel_or_quit(self) -> None:
        try:
            set_locale("es")
            repl = OllamaREPL(runtime=make_mock_runtime())
            app = OllamaAgentApp(repl)

            expected_interrupt = _("Interrupt")
            expected_cancel_quit = _("Interrupt/Quit")
            expected_copy = _("Copy")
            assert expected_interrupt != "Interrupt"
            assert expected_cancel_quit != "Interrupt/Quit"
            assert expected_copy != "Copy"

            key_map = app._bindings.key_to_bindings
            assert len(key_map["ctrl+c"]) == 1
            assert key_map["ctrl+c"][0].action == "cancel_or_quit"
            assert key_map["ctrl+c"][0].description == expected_cancel_quit
            assert key_map["escape"][0].description == expected_interrupt
            for copy_key in ("super+c", "ctrl+shift+c", "ctrl+insert"):
                assert key_map[copy_key][0].action == "copy_selection"
                assert key_map[copy_key][0].description == expected_copy
            assert "ctrl+q" in key_map

            async with app.run_test() as pilot:
                with patch.object(app, "action_cancel_or_quit") as mock_action:
                    await pilot.press("ctrl+c")
                    await pilot.pause()
                    mock_action.assert_called_once()
        finally:
            set_locale("en")

    async def test_task_run_failure_cleanup_error_and_mid_run_yolo_preserved(self) -> None:
        runtime = make_mock_runtime(settings=Settings())
        runtime.settings.model.name = "chat-model"
        runtime.settings.model.reasoning_effort = "medium"
        repl = OllamaREPL(runtime=runtime)
        repl.task_ctx.task_manager.save(
            "deploy",
            Task(title="Deploy", prompt="Deploy now", model="task-model", reasoning_effort="high"),
            overwrite=True,
        )
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            sys_out = app.query_one(SystemOutputWidget)

            # 1. Forward reload failure mounts NO orphaned widgets, skips redundant reload, restores settings & UI
            runtime.reload = AsyncMock(side_effect=RuntimeError("forward boom"))
            await run_slash_command(app, "/task run deploy -y")
            await pilot.pause()
            assert runtime.reload.await_count == 1
            assert list(chat_scroll.query(AgentResponse)) == []
            assert runtime.settings.model.name == "chat-model"
            assert runtime.settings.model.reasoning_effort == "medium"
            assert not runtime.yolo_mode
            assert "forward boom" in str(sys_out.render())

            # 2. Cleanup reload failure does NOT crash worker, restores settings & UI, and shows coral notice
            runtime.reload = AsyncMock(side_effect=[None, RuntimeError("cleanup boom")])
            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", AsyncMock()):
                await run_slash_command(app, "/task run deploy -y")
                await pilot.pause()
            assert runtime.settings.model.name == "chat-model"
            assert not runtime.yolo_mode
            assert not app.query_one("#input-container").has_class("yolo-mode")
            assert sys_out.display
            assert "cleanup boom" in str(sys_out.render())

            # 3. Mid-run /yolo on during task WITHOUT -y is NOT clobbered on task finish
            runtime.reload = AsyncMock()
            runtime.yolo_mode = False

            async def toggle_yolo_mid_stream(_rt: object, _prompt: object, _renderer: object, **_kw: object) -> None:
                await run_slash_command(app, "/yolo on")

            with patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=toggle_yolo_mid_stream):
                await run_slash_command(app, "/task run deploy")
                await pilot.pause()
            assert runtime.yolo_mode
            assert runtime.settings.model.name == "chat-model"

            # 4. cancel_approval keeps cleanup failure notice visible and still releases approval + focuses input
            app._is_approval_pending = True
            app.set_post_stream_cleanup(AsyncMock(side_effect=RuntimeError("cancel cleanup boom")))
            await app.cancel_approval()
            await pilot.pause()
            assert not app.is_approval_pending
            assert app.focused is app.query_one(ReplInput)
            assert "cancel cleanup boom" in str(sys_out.render())

    async def test_run_stream_closes_renderer_once_and_restores_focus_on_cancel_and_submit(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            inp = app.query_one(ReplInput)

            # 1. Renderer.close() is idempotent and run_stream closes it even if stream fails before entering try
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            renderer = _TUIStreamingRenderer(app, chat_scroll, agent_msg)
            with patch.object(renderer._timer, "stop", wraps=renderer._timer.stop) as spy_stop:
                renderer.close()
                renderer.close()
                spy_stop.assert_called_once()

            created_renderers: list[_TUIStreamingRenderer] = []
            orig_init = _TUIStreamingRenderer.__init__

            def capture_init(self_r: _TUIStreamingRenderer, *args: object, **kwargs: object) -> None:
                orig_init(self_r, *args, **kwargs)  # type: ignore[arg-type]
                created_renderers.append(self_r)

            with (
                patch.object(_TUIStreamingRenderer, "__init__", capture_init),
                patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=RuntimeError("early fail")),
            ):
                await app.run_stream("hi", chat_scroll, agent_msg)
            assert len(created_renderers) == 1
            assert created_renderers[0]._closed

            # 2. Focus restored to ReplInput on CancelledError in run_stream
            app.query_one("#chat-scroll").focus()
            with (
                patch("ollama_agent.interfaces.tui.app.stream_agent_events", side_effect=asyncio.CancelledError()),
                pytest.raises(asyncio.CancelledError),
            ):
                await app.run_stream("cancel me", chat_scroll, agent_msg)
            assert app.focused is inp

            # 3. Focus restored to ReplInput immediately when ApprovalPanel is submitted
            panel = app.query_one(ApprovalPanel)
            interrupt_event = {
                "type": "interrupt",
                "interrupts": [
                    SimpleNamespace(
                        id="intr-focus",
                        value={"action_requests": [{"name": "execute", "args": {"command": "echo ok"}}]},
                    )
                ],
            }
            app.show_approval_panel(interrupt_event, chat_scroll, agent_msg)
            await pilot.pause()
            assert app.focused is not inp

            gate = asyncio.Event()

            async def slow_resume(*_a: object, **_kw: object) -> None:
                await gate.wait()

            with patch.object(app, "_handle_approval_decision", side_effect=slow_resume):
                await pilot.press("y")
                await pilot.pause()
                assert app.focused is inp
                assert not panel.display
                gate.set()
                await pilot.pause()

    async def test_immediate_command_preserves_running_immediate_worker_and_reset_cancel_notice(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        started = asyncio.Event()
        cancelled = False

        async def slow_mcp(_args: list[str]) -> None:
            nonlocal cancelled
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled = True
                raise

        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            with patch.object(repl, "get_commands", return_value={"/mcp": slow_mcp}):
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/mcp list"))
                await asyncio.wait_for(started.wait(), timeout=2.0)
                first_worker = app._current_worker
                assert first_worker is not None

                # Submitting a second immediate command must NOT clobber the running worker
                app.on_repl_input_submitted(ReplInput.Submitted(inp, "/yolo"))
                await pilot.pause()
                assert app._current_worker is first_worker

                # Dismiss /yolo output first, then cancel slow_mcp worker
                app.action_cancel_generation()
                app.action_cancel_generation()
                await pilot.pause()
                assert cancelled

            # reset_cancel_notice also clears stale _cleared_queue_on_cancel
            app._cleared_queue_on_cancel = True
            app._cancel_notice_shown = True
            app.reset_cancel_notice()
            assert not app._cleared_queue_on_cancel
            assert not app._cancel_notice_shown

    async def test_session_resume_stealth_guard_and_atomic_failure(self) -> None:
        runtime = make_mock_runtime(thread_id="orig_thread", last_context_tokens=77)
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            sys_out = app.query_one(SystemOutputWidget)
            await chat_scroll.mount(UserMessage("Existing message"))
            await pilot.pause()

            # 1. Stealth mode rejects /session resume without touching thread_id or scroll
            runtime.stealth_mode = True
            await run_slash_command(app, "/session resume target_123")
            assert runtime.thread_id == "orig_thread"
            assert len(chat_scroll.children) == 1
            assert "stealth" in str(sys_out.render()).lower()
            runtime.stealth_mode = False

            # 2. Failure during get_thread_messages keeps thread_id, tokens, and scroll intact
            runtime.get_thread_messages = AsyncMock(side_effect=RuntimeError("db read failed"))
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="target_123"):
                await run_slash_command(app, "/session resume target_123")
            assert runtime.thread_id == "orig_thread"
            assert runtime.last_context_tokens == 77
            assert len(chat_scroll.children) == 1
            assert "db read failed" in str(sys_out.render())

    async def test_session_and_creator_case_insensitive_and_approval_cleanup(self) -> None:
        runtime = make_mock_runtime(thread_id="orig_thread")
        repl = OllamaREPL(runtime=runtime)
        app = OllamaAgentApp(repl)

        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            interrupt = {
                "type": "interrupt",
                "interrupts": [
                    SimpleNamespace(
                        id="intr-prior",
                        value={"action_requests": [{"name": "execute", "args": {"command": "ls"}}]},
                    )
                ],
            }

            # 1. Resuming dismisses any prior approval and awaits pending post-stream cleanup
            app.show_approval_panel(interrupt, chat_scroll, agent_msg)
            cleanup_mock = AsyncMock()
            app.set_post_stream_cleanup(cleanup_mock)
            runtime.get_thread_messages = AsyncMock(return_value=[HumanMessage(content="Restored")])
            runtime.count_effective_tokens = AsyncMock(return_value=15)
            runtime.get_pending_interrupts = AsyncMock(return_value=())
            with patch("ollama_agent.interfaces.tui.commands.resume_session", return_value="target_123"):
                await run_slash_command(app, "/SESSION RESUME target_123")
                await pilot.pause()
            cleanup_mock.assert_awaited_once()
            assert not app.is_approval_pending
            assert runtime.thread_id == "target_123"
            assert runtime.last_context_tokens == 15

            # 2. /SESSION NEW dismisses active approval and awaits pending cleanup
            app.show_approval_panel(interrupt, chat_scroll, AgentResponse())
            cleanup_new = AsyncMock()
            app.set_post_stream_cleanup(cleanup_new)
            await run_slash_command(app, "/SESSION NEW")
            await pilot.pause()
            cleanup_new.assert_awaited_once()
            assert not app.is_approval_pending
            assert runtime.thread_id != "target_123"

            # 3. Case-insensitive /TASK CREATE and /SKILL CREATE dispatch correctly
            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/TASK CREATE demo-task")
                mock_stream.assert_awaited_once()
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("task-creator",)

            with patch.object(app, "run_stream", new_callable=AsyncMock) as mock_stream:
                await run_slash_command(app, "/SKILL CREATE demo-skill")
                mock_stream.assert_awaited_once()
                assert mock_stream.call_args.kwargs["pinned_skills"] == ("skill-creator",)

    async def test_startup_rag_model_mismatch_warning_displayed_on_mount(self) -> None:
        repl_no_warn = OllamaREPL(runtime=make_mock_runtime())
        assert repl_no_warn.active_rag_warning is None
        app_no_warn = OllamaAgentApp(repl_no_warn)
        async with app_no_warn.run_test() as pilot:
            await pilot.pause()
            assert not app_no_warn.query_one(SystemOutputWidget).display

        repl_warn = OllamaREPL(runtime=make_mock_runtime())
        warning_text = "Database 'docs' was indexed with 'old-embed', current model is 'new-embed'."
        repl_warn._rag_ctx = MagicMock(
            rag_manager=MagicMock(current_database="docs", model_mismatch_warning=warning_text)
        )
        assert repl_warn.active_rag_warning == warning_text
        app_warn = OllamaAgentApp(repl_warn)
        async with app_warn.run_test() as pilot:
            await pilot.pause()
            sys_out = app_warn.query_one(SystemOutputWidget)
            assert sys_out.display
            rendered = str(sys_out.render())
            assert "⚠" in rendered
            assert warning_text in rendered


class TestOllamaREPLUnit(unittest.IsolatedAsyncioTestCase):
    """Unit tests for OllamaREPL lifecycle, cleanup, YOLO handler, and Windows command splitting."""

    def test_repl_yolo_handler_is_sync_without_reload(self) -> None:
        runtime = make_mock_runtime()
        runtime.settings.hitl = HITLSettings(interrupt_read_paths=["/agent/**"])
        repl = OllamaREPL(runtime=runtime)
        OllamaAgentApp(repl)

        toggled_on = repl.apply_yolo([])
        assert "on" in toggled_on
        assert runtime.yolo_mode
        turned_off = repl.apply_yolo(["off"])
        assert "off" in turned_off
        assert not runtime.yolo_mode
        turned_on = repl.apply_yolo(["on"])
        assert "on" in turned_on
        assert runtime.yolo_mode
        runtime.reload.assert_not_called()

    async def test_repl_cleanup_and_startup_rag_error_still_cleans_up(self) -> None:
        runtime = make_mock_runtime(aclose=AsyncMock())
        repl = OllamaREPL(runtime=runtime, rag_database="missing_db")

        rag_mgr = MagicMock(aclose=AsyncMock())
        rag_ctx = MagicMock(rag_manager=rag_mgr)

        repl._rag_ctx = rag_ctx
        with (
            patch.object(repl, "_get_rag_ctx", return_value=rag_ctx),
            patch(
                "ollama_agent.interfaces.tui.repl.load_rag_database",
                AsyncMock(side_effect=RAGError("Database 'missing_db' not found")),
            ),
            pytest.raises(RAGError, match="missing_db"),
        ):
            await repl.run()

        rag_mgr.aclose.assert_awaited_once()
        runtime.aclose.assert_awaited_once()
        assert repl._rag_ctx is None

    async def test_repl_cleanup_closes_runtime_even_when_rag_aclose_fails(self) -> None:
        runtime = make_mock_runtime(aclose=AsyncMock())
        repl = OllamaREPL(runtime=runtime)
        rag_mgr = MagicMock(aclose=AsyncMock(side_effect=RuntimeError("rag close boom")))
        repl._rag_ctx = MagicMock(rag_manager=rag_mgr)

        with pytest.raises(RuntimeError, match="rag close boom"):
            await repl.cleanup()

        rag_mgr.aclose.assert_awaited_once()
        runtime.aclose.assert_awaited_once()
        assert repl._rag_ctx is None

    async def test_repl_cleanup_without_rag_still_closes_runtime(self) -> None:
        runtime = make_mock_runtime(aclose=AsyncMock())
        repl = OllamaREPL(runtime=runtime)
        await repl.cleanup()
        runtime.aclose.assert_awaited_once()

    def test_split_command_line_preserves_windows_backslashes(self) -> None:
        with patch("ollama_agent.interfaces.tui.commands.os.name", "nt"):
            assert _split_command_line(r"/rag add C:\Users\alice\doc.txt") == [
                "/rag",
                "add",
                r"C:\Users\alice\doc.txt",
            ]
            assert _split_command_line(r'/rag add "C:\My Docs\notes.md" --dir') == [
                "/rag",
                "add",
                r"C:\My Docs\notes.md",
                "--dir",
            ]
            assert _split_command_line(r'/task run deploy msg="hello world" path="C:\My Docs\a.txt"') == [
                "/task",
                "run",
                "deploy",
                "msg=hello world",
                r"path=C:\My Docs\a.txt",
            ]
            assert _split_command_line("/queue rm #1") == ["/queue", "rm", "#1"]
