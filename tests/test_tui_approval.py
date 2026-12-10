"""Tests for ApprovalPanel, approval_format, and HITL decision workflows."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from conftest import make_mock_runtime
from textual.containers import ScrollableContainer
from textual.content import Content
from textual.widgets import Button, Input, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.widgets import AgentFooter, AgentResponse, ApprovalPanel, ReplInput
from ollama_agent.interfaces.tui.widgets.approval_format import (
    format_action_details,
    format_approval_header,
    format_custom_payload,
    format_question_header_and_details,
)
from ollama_agent.interfaces.tui.widgets.messages import ApprovalOutcomeMessage
from ollama_agent.streaming import InterruptGroup, PendingAction


def _make_approval_app() -> tuple[OllamaAgentApp, OllamaREPL]:
    repl = OllamaREPL(runtime=make_mock_runtime())
    return OllamaAgentApp(repl), repl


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


class TestApprovalPanel(unittest.IsolatedAsyncioTestCase):
    """Pilot tests for ApprovalPanel views, shortcuts, validation, and Textual messages."""

    async def test_option_list_navigation_and_enter(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(_single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                opts = panel.query_one("#approval-options", OptionList)
                assert panel.display
                assert app.focused is opts
                assert opts.highlighted == 0

                await pilot.press("down", "j", "j", "k")
                assert opts.highlighted == 2
                await pilot.press("enter")
                await pilot.pause()

                mock_handle.assert_awaited_once()
                assert mock_handle.call_args.args[0] == {"intr-1": {"decisions": [{"type": "reject"}]}}
                assert not panel.display
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "Rejected" in str(outcomes[0].render())

    async def test_direct_shortcuts_letters_digits_and_cancel(self) -> None:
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
                app, repl = _make_approval_app()
                async with app.run_test() as pilot:
                    chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
                    agent_msg = AgentResponse()
                    await chat_scroll.mount(agent_msg)
                    panel = app.query_one(ApprovalPanel)

                    with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                        panel.start(_single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                        await pilot.pause()
                        await pilot.press(key)
                        await pilot.pause()

                        mock_handle.assert_awaited_once()
                        assert mock_handle.call_args.args[0] == expected_resume
                        assert ("execute" in repl.runtime.auto_approved_tools) == expected_auto

        for cancel_key in ("c", "6"):
            with self.subTest(cancel_key=cancel_key):
                app, _repl = _make_approval_app()
                async with app.run_test() as pilot:
                    chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
                    agent_msg = AgentResponse()
                    await chat_scroll.mount(agent_msg)
                    panel = app.query_one(ApprovalPanel)

                    with (
                        patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle,
                        patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel,
                    ):
                        panel.start(_single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                        await pilot.pause()
                        await pilot.press(cancel_key)
                        await pilot.pause()

                        mock_handle.assert_not_awaited()
                        mock_cancel.assert_awaited_once()
                        assert not panel.display

    async def test_reject_with_reason_and_back_escape(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(_single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                await pilot.press("r")
                await pilot.pause()
                assert panel.current_view == "reject_reason"
                assert "Input required" in str(footer.render())

                await pilot.press("escape")
                await pilot.pause()
                assert panel.current_view == "menu"
                assert panel.display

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

    async def test_edit_execute_single_line_command(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    _single_group(name="execute", args={"command": "rm -rf ./build"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("e")
                await pilot.pause()
                assert panel.current_view == "edit_command"
                inp = panel.query_one("#approval-input", Input)
                assert inp.value == "rm -rf ./build"

                inp.value = "   "
                await pilot.press("enter")
                await pilot.pause()
                assert panel.query_one("#approval-error", Static).display
                mock_handle.assert_not_awaited()

                inp.value = "ls -la ./build"
                await pilot.press("enter")
                await pilot.pause()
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
                outcome_text = str(list(agent_msg.query(ApprovalOutcomeMessage))[-1].render())
                assert "ls -la ./build" in outcome_text
                assert "rm -rf ./build" not in outcome_text
                assert "Edited" in outcome_text

    async def test_edit_execute_multiline_and_extra_args(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            # 1. Multiline execute command opens TextArea editor preserving newlines
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    _single_group(name="execute", args={"command": "echo line1\necho line2"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("e")
                await pilot.pause()
                assert panel.current_view == "edit_command_multiline"
                assert panel.in_subview
                editor = panel.query_one("#approval-editor", TextArea)
                assert editor.text == "echo line1\necho line2"
                editor.text = "echo a\necho b"
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {
                        "decisions": [
                            {
                                "type": "edit",
                                "edited_action": {"name": "execute", "args": {"command": "echo a\necho b"}},
                            }
                        ]
                    }
                }

            # 2. execute with extra args opens JSON editor so extra args are editable
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    _single_group(name="execute", args={"command": "pytest", "timeout": 60}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("e")
                await pilot.pause()
                assert panel.current_view == "edit_json"
                editor = panel.query_one("#approval-editor", TextArea)
                assert json.loads(editor.text) == {"command": "pytest", "timeout": 60}
                editor.text = json.dumps({"command": "pytest -q", "timeout": 120})
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {
                        "decisions": [
                            {
                                "type": "edit",
                                "edited_action": {"name": "execute", "args": {"command": "pytest -q", "timeout": 120}},
                            }
                        ]
                    }
                }

    async def test_edit_json_validation_back_and_save(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    _single_group(name="write_file", args={"file_path": "/a.txt", "content": "old"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("2")
                await pilot.pause()

                assert panel.current_view == "edit_json"
                editor = panel.query_one("#approval-editor", TextArea)
                assert json.loads(editor.text) == {"file_path": "/a.txt", "content": "old"}

                editor.text = "{broken"
                await pilot.press("ctrl+s")
                await pilot.pause()
                err = panel.query_one("#approval-error", Static)
                assert err.display
                assert "Invalid JSON" in str(err.render())

                editor.text = '["not", "dict"]'
                panel.on_button_pressed(Button.Pressed(panel.query_one("#approval-save-btn", Button)))
                await pilot.pause()
                assert err.display
                assert "JSON object" in str(err.render())

                panel.on_button_pressed(Button.Pressed(panel.query_one("#approval-back-btn", Button)))
                await pilot.pause()
                assert panel.current_view == "menu"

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

    async def test_respond_mode_for_ask_user(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(
                    _single_group(
                        name="ask_user",
                        args={"question": "Deploy to staging?"},
                        allowed=("respond",),
                        agent_name="deployer",
                    ),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                assert panel.current_view == "respond"
                assert panel.has_class("question-mode")
                assert "Input required" in str(footer.render())
                assert "[deployer]" in str(panel.query_one("#approval-header", Static).render())
                assert "Deploy to staging?" in str(panel.query_one("#approval-details", Static).render())

                inp = panel.query_one("#approval-input", Input)
                inp.value = "   "
                await pilot.press("enter")
                await pilot.pause()
                assert panel.query_one("#approval-error", Static).display
                mock_handle.assert_not_awaited()

                inp.value = "staging"
                await pilot.press("enter")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {"decisions": [{"type": "respond", "message": "staging"}]}
                }
                assert not panel.has_class("question-mode")
                outcome_text = str(list(agent_msg.query(ApprovalOutcomeMessage))[-1].render())
                assert "[deployer]" in outcome_text
                assert "Deploy to staging?" in outcome_text
                assert "↳" in outcome_text
                assert "staging" in outcome_text

    async def test_mixed_and_direct_non_ask_user_respond(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            footer = app.query_one(AgentFooter)

            mixed_group = _single_group(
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
                assert panel.current_view == "respond"
                assert panel.in_subview

                await pilot.press("escape")
                await pilot.pause()
                assert panel.current_view == "menu"

                await pilot.press("d")
                await pilot.pause()
                panel.query_one("#approval-input", Input).value = "override result"
                await pilot.press("enter")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {
                    "intr-1": {"decisions": [{"type": "respond", "message": "override result"}]}
                }

            direct_group = _single_group(name="fetch_secret", args={"key": "api_token"}, allowed=("respond",))
            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                panel.start(direct_group, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                assert not panel.in_subview
                assert "fetch_secret" in str(panel.query_one("#approval-header", Static).render())
                assert "api_token" in str(panel.query_one("#approval-details", Static).render())
                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()

    async def test_custom_payload_uses_parse_custom_reply_and_escape_cancels(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            groups = [InterruptGroup(interrupt_id="custom-9", custom_payload={"confirm": "migrate"}, is_custom=True)]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                assert panel.current_view == "custom"
                assert panel.has_class("question-mode")
                panel.query_one("#approval-input", Input).value = '{"ok": true}'
                await pilot.press("enter")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {"custom-9": {"ok": True}}

            # Scalar text like "123" or "true" stays a string (no silent JSON scalar coercion)
            none_groups = [InterruptGroup(interrupt_id="custom-none", custom_payload=None, is_custom=True)]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(none_groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                panel.query_one("#approval-input", Input).value = "123"
                await pilot.press("enter")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {"custom-none": "123"}

            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                assert not panel.display

    async def test_sequential_batch_subagent_badge_and_no_auto_approve_leak_on_cancel(self) -> None:
        app, repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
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

                await pilot.press("y")
                await pilot.pause()
                mock_handle.assert_not_awaited()
                assert "(2/2)" in str(header.render())

                await pilot.press("n")
                await pilot.pause()
                assert mock_handle.call_args.args[0] == {
                    "intr-a": {"decisions": [{"type": "approve"}]},
                    "intr-b": {"decisions": [{"type": "reject"}]},
                }

            # Allow step 1 ('a') then cancel step 2 ('c'): must NOT leak into auto_approved_tools
            with (
                patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle,
                patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel,
            ):
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()
                await pilot.press("a")
                await pilot.pause()
                assert repl.runtime.auto_approved_tools == set()
                await pilot.press("c")
                await pilot.pause()
                mock_handle.assert_not_awaited()
                mock_cancel.assert_awaited_once()
                assert repl.runtime.auto_approved_tools == set()

    async def test_shortcuts_ignored_in_inputs_and_subview_escape_preserves_queue(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            repl_input = app.query_one(ReplInput)

            app.prompt_queue.append("queued followup")
            app.update_queue_ui()

            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(_single_group(), scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                repl_input.focus()
                await pilot.pause()
                await pilot.press("y", "n", "1", "c")
                await pilot.pause()
                assert repl_input.text == "yn1c"
                assert panel.is_active
                mock_handle.assert_not_awaited()

                panel.query_one("#approval-options", OptionList).focus()
                await pilot.press("r")
                await pilot.pause()
                await pilot.press("y", "n")
                await pilot.pause()
                assert panel.query_one("#approval-input", Input).value == "yn"
                assert panel.in_subview

                app.action_cancel_generation()
                await pilot.pause()
                assert panel.current_view == "menu"
                assert list(app.prompt_queue) == ["queued followup"]

                await pilot.press("e")
                await pilot.pause()
                app.action_cancel_or_quit()
                await pilot.pause()
                assert panel.current_view == "menu"
                assert list(app.prompt_queue) == ["queued followup"]

            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                await pilot.press("escape")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                assert not panel.display
                assert list(app.prompt_queue) == []

    async def test_approval_outcome_merge_and_non_merge_for_reject_and_cancel(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            # Mergeable outcomes: approved, allowed, edited
            for variant, label, tool_name, agent_name in (
                ("approved", "Approved", "execute", "worker"),
                ("allowed", "Allowed for session & approved", "write_file", None),
                ("edited", "Edited", "execute", None),
            ):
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
                tc = agent_msg.add_tool_call(tool_name, agent=agent_name, summary="ls -la", call_id=f"c-{variant}")
                await pilot.pause()
                assert list(agent_msg.query(ApprovalOutcomeMessage)) == []
                assert tc.approval_variant == variant
                assert label in str(tc.render())

            # Rejected & cancelled stay mounted and do not merge
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock):
                panel.start(
                    _single_group(name="execute", args={"command": "rm -rf /tmp/demo"}, agent_name="worker"),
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
            assert "rm -rf /tmp/demo" in str(outcomes[0].render())
            assert "Rejected" in str(outcomes[0].render())

            with patch.object(app, "cancel_approval", new_callable=AsyncMock):
                panel.start(
                    _single_group(name="write_file", args={"file_path": "/etc/demo.conf", "content": "x"}),
                    scroll=chat_scroll,
                    agent_msg=agent_msg,
                )
                await pilot.pause()
                await pilot.press("c")
                await pilot.pause()
            outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
            assert len(outcomes) == 2
            assert "/etc/demo.conf" in str(outcomes[1].render())
            assert "Cancelled" in str(outcomes[1].render())

    async def test_edit_json_geometry_at_80x24(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test(size=(80, 24)) as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            big_content = "\n".join(f"line {i}" for i in range(40))
            panel.start(
                _single_group(name="write_file", args={"file_path": "/big.txt", "content": big_content}),
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()
            await pilot.press("e")
            await pilot.pause()

            assert not panel.query_one("#approval-details-scroll").display
            editor = panel.query_one("#approval-editor", TextArea)
            editor_bar = panel.query_one("#approval-editor-bar")
            assert editor.display
            assert editor.region.height >= 3
            assert editor_bar.display
            assert editor_bar.region.bottom <= 24

    async def test_content_preserves_adversarial_markup_and_backslashes(self) -> None:
        adversarial = "[A-Z] [$HOME] [ @click=app.exit]click [/unclosed C:\\"
        action = PendingAction(
            name=f"tool_{adversarial}",
            args={"command": adversarial, "extra": adversarial},
            description=adversarial,
            agent_name=adversarial,
            allowed_decisions=("approve", "edit", "reject"),
        )
        header = format_approval_header(action, " (1/1)")
        details = format_action_details(action)
        q_action = PendingAction(
            name="ask_user",
            args={"question": adversarial},
            description=adversarial,
            agent_name=adversarial,
            allowed_decisions=("respond",),
        )
        q_header, q_details = format_question_header_and_details(q_action, "")
        custom_str = format_custom_payload(adversarial)

        for rendered in (header, details, q_header, q_details, custom_str):
            assert isinstance(rendered, Content)
            assert adversarial in str(rendered)
            assert all("@click" not in str(span.style) for span in rendered.spans)

        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            panel.start(
                [InterruptGroup(interrupt_id="intr-adv", actions=(action,))],
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()

            assert adversarial in str(panel.query_one("#approval-header", Static).render())
            assert adversarial in str(panel.query_one("#approval-details", Static).render())
            panel._set_error(adversarial)
            assert adversarial in str(panel.query_one("#approval-error", Static).render())

    async def test_stale_option_selected_and_non_editor_button_events_ignored(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)
            opts = panel.query_one("#approval-options", OptionList)
            save_btn = panel.query_one("#approval-save-btn", Button)
            back_btn = panel.query_one("#approval-back-btn", Button)

            groups = [
                InterruptGroup(
                    interrupt_id="intr-1",
                    actions=(
                        PendingAction(
                            name="execute",
                            args={"command": "echo 1"},
                            allowed_decisions=("approve", "edit", "reject"),
                        ),
                        PendingAction(
                            name="delete",
                            args={"file_path": "/work/a"},
                            allowed_decisions=("approve", "reject"),
                        ),
                    ),
                )
            ]
            with patch.object(app, "_handle_approval_decision", new_callable=AsyncMock) as mock_handle:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                # Buttons must be ignored when not in an editor view
                panel.on_button_pressed(Button.Pressed(save_btn))
                panel.on_button_pressed(Button.Pressed(back_btn))
                assert panel.current_view == "menu"
                mock_handle.assert_not_awaited()

                # Stale Option instance from step 1 must be ignored after advancing to step 2
                stale_step1_option = opts.get_option_at_index(0)
                await pilot.press("y")
                await pilot.pause()
                assert "(2/2)" in str(panel.query_one("#approval-header", Static).render())

                panel.on_option_list_option_selected(OptionList.OptionSelected(opts, stale_step1_option, 0))
                await pilot.pause()
                assert panel.is_active
                assert "(2/2)" in str(panel.query_one("#approval-header", Static).render())
                mock_handle.assert_not_awaited()

                # Button press in non-editor input subview must also be ignored
                await pilot.press("r")
                await pilot.pause()
                assert panel.current_view == "reject_reason"
                panel.on_button_pressed(Button.Pressed(save_btn))
                panel.on_button_pressed(Button.Pressed(back_btn))
                assert panel.current_view == "reject_reason"

                # Detached option when inactive must also be a no-op
                panel.dismiss()
                panel.on_option_list_option_selected(
                    OptionList.OptionSelected(opts, Option("1. Approve", id="approve"), 0)
                )
                assert not panel.is_active

    async def test_non_json_serializable_tool_args_render_and_open_editor(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            panel.start(
                _single_group(name="write_file", args={"path": Path("/work/demo.txt"), "tags": {"a"}}),
                scroll=chat_scroll,
                agent_msg=agent_msg,
            )
            await pilot.pause()
            assert "/work/demo.txt" in str(panel.query_one("#approval-details", Static).render())

            await pilot.press("e")
            await pilot.pause()
            assert panel.current_view == "edit_json"
            parsed = json.loads(panel.query_one("#approval-editor", TextArea).text)
            assert parsed["path"] == "/work/demo.txt"

    async def test_cancel_multistep_batch_removes_prior_step_outcomes(self) -> None:
        app, _repl = _make_approval_app()
        async with app.run_test() as pilot:
            chat_scroll = app.query_one("#chat-scroll", ScrollableContainer)
            agent_msg = AgentResponse()
            await chat_scroll.mount(agent_msg)
            panel = app.query_one(ApprovalPanel)

            groups = [
                InterruptGroup(
                    interrupt_id="intr-batch",
                    actions=(
                        PendingAction(
                            name="execute",
                            args={"command": "echo step1"},
                            allowed_decisions=("approve", "edit", "reject"),
                        ),
                        PendingAction(
                            name="delete",
                            args={"file_path": "/work/step2"},
                            allowed_decisions=("approve", "reject"),
                        ),
                    ),
                )
            ]
            with patch.object(app, "cancel_approval", new_callable=AsyncMock) as mock_cancel:
                panel.start(groups, scroll=chat_scroll, agent_msg=agent_msg)
                await pilot.pause()

                await pilot.press("y")
                await pilot.pause()
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "Approved" in str(outcomes[0].render())

                await pilot.press("c")
                await pilot.pause()
                mock_cancel.assert_awaited_once()
                outcomes = list(agent_msg.query(ApprovalOutcomeMessage))
                assert len(outcomes) == 1
                assert "Cancelled" in str(outcomes[0].render())
                assert "Approved" not in str(outcomes[0].render())
