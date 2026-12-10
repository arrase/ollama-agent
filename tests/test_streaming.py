from __future__ import annotations

import asyncio
import io
import threading
import unittest
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langgraph.types import Command
from rich.console import Console

from ollama_agent.streaming import (
    ApprovalOption,
    InterruptGroup,
    PendingAction,
    build_approval_options,
    build_decision,
    build_resume_payload,
    extract_execute_command,
    parse_custom_reply,
    parse_interrupts,
    run_non_interactive,
)
from ollama_agent.streaming.base import StreamingRenderer
from ollama_agent.streaming.console_renderer import ConsoleStreamingRenderer
from ollama_agent.streaming.events import stream_agent_events


class DummyRenderer(StreamingRenderer):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.handled: list[tuple[str, dict[str, Any]]] = []
        self.warnings: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.closed = False

    def on_event(self, event: dict[str, Any]) -> None:
        super().on_event(event)
        self.events.append(event)

    def on_text_delta(self, event: dict[str, Any]) -> None:
        self.handled.append(("text_delta", event))

    def on_reasoning_delta(self, event: dict[str, Any]) -> None:
        self.handled.append(("reasoning_delta", event))

    def on_tool_call(self, event: dict[str, Any]) -> None:
        self.handled.append(("tool_call", event))

    def on_tool_output(self, event: dict[str, Any]) -> None:
        self.handled.append(("tool_output", event))

    def on_warning(self, event: dict[str, Any]) -> None:
        self.handled.append(("warning", event))
        self.warnings.append(event)

    def on_error(self, event: dict[str, Any]) -> None:
        self.handled.append(("error", event))
        self.errors.append(event)

    async def handle_interrupt(self, event: dict[str, Any], runtime: object) -> dict[str, Any] | None:
        _ = event, runtime
        return None

    def close(self) -> None:
        self.closed = True


class TestStreamingSystem(unittest.IsolatedAsyncioTestCase):
    """Unit tests for streaming base classes, console renderer, and event pipeline."""

    def test_base_streaming_renderer_dispatch(self) -> None:
        renderer = DummyRenderer()
        dispatched: list[dict[str, Any]] = [
            {"type": "text_delta", "content": "hello"},
            {"type": "reasoning_delta", "content": "think"},
            {"type": "tool_call", "name": "search"},
            {"type": "tool_output", "name": "search", "output_len": 10},
            {"type": "error", "content": "boom"},
            {"type": "warning", "content": "careful"},
        ]
        for event in dispatched:
            renderer.on_event(event)
        renderer.on_event({"type": "unknown_event", "content": "ignored"})

        assert renderer.handled == [(str(event["type"]), event) for event in dispatched]
        assert renderer.errors == [dispatched[4]]
        assert renderer.warnings == [dispatched[5]]

    def test_console_streaming_renderer_skips_unknown_type(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        renderer.on_event({"type": "agent_update", "content": "state"})
        assert not renderer._live_active
        assert not renderer._banner_shown
        renderer.close()
        assert console.export_text().strip() == ""

    def test_console_streaming_renderer_reasoning_is_pure_delta(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)

        renderer.on_event({"type": "reasoning_delta", "content": "the"})
        renderer.on_event({"type": "reasoning_delta", "content": "the"})
        renderer.close()

        out = console.export_text()
        assert "thethe" in out

    def test_console_streaming_renderer_deltas(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)

        renderer.on_event({"type": "text_delta", "content": "Hello world\n"})
        renderer.on_event({"type": "reasoning_delta", "content": "Thinking step\n"})
        renderer.on_event({"type": "tool_call", "name": "search"})
        renderer.on_event({"type": "tool_output", "name": "search", "output_len": 42})
        renderer.on_event({"type": "error", "content": "Network failure"})
        renderer.on_event({"type": "warning", "content": "Slow connection"})
        renderer.close()

        out = console.export_text()
        assert "Hello world" in out
        assert "Thinking step" in out
        assert "Calling tool" in out
        assert "Tool output received" in out
        assert "Network failure" in out
        assert "Slow connection" in out

    def test_console_streaming_renderer_throttles_markdown_and_flushes_on_close(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        timestamps = iter([1.00, 1.02, 1.05, 1.09, 1.11, 1.12])

        with (
            patch("ollama_agent.streaming.console_renderer.time.monotonic", side_effect=timestamps),
            patch.object(renderer.live, "update", wraps=renderer.live.update) as mock_update,
        ):
            for chunk in ("A", "B", "C", "D", "E"):
                renderer.on_event({"type": "text_delta", "content": chunk})
            # 1.00 (initial) + 1.09 (>= 0.08s later) -> only 2 live updates for 5 deltas.
            assert mock_update.call_count == 2
            renderer.close()
            # Final flush on close renders buffered "E".
            assert mock_update.call_count == 3

        assert "ABCDE" in console.export_text()

    def test_console_streaming_renderer_resets_live_after_tool_call_in_tty(self) -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=True, force_interactive=True, width=80, color_system=None)
        renderer = ConsoleStreamingRenderer(console=console)

        renderer.on_event({"type": "text_delta", "content": "Line 1\n\nLine 2"})
        renderer.on_event({"type": "tool_call", "name": "search"})
        renderer.on_event({"type": "tool_output", "name": "search", "output_len": 10})
        renderer.on_event({"type": "text_delta", "content": "Second text"})
        renderer.close()

        output = buf.getvalue()
        assert "\x1b[1A" not in output
        assert "Line 1" in output
        assert "Calling tool: search" in output
        assert "Second text" in output

    def test_console_streaming_renderer_adds_newline_after_live_in_non_tty(self) -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=80)
        renderer = ConsoleStreamingRenderer(console=console)

        renderer.on_event({"type": "text_delta", "content": "First text"})
        renderer.on_event({"type": "tool_call", "name": "search"})
        renderer.on_event({"type": "tool_output", "name": "search", "output_len": 10})
        renderer.on_event({"type": "text_delta", "content": "Second text"})
        renderer.on_event({"type": "warning", "content": "Watch out"})
        renderer.close()

        lines = buf.getvalue().splitlines()
        first_idx = next(i for i, line in enumerate(lines) if "First text" in line)
        tool_idx = next(i for i, line in enumerate(lines) if "Calling tool: search" in line)
        second_idx = next(i for i, line in enumerate(lines) if "Second text" in line)
        warn_idx = next(i for i, line in enumerate(lines) if "Watch out" in line)
        assert first_idx < tool_idx
        assert second_idx < warn_idx
        assert "Calling tool: search" not in lines[first_idx]
        assert "Watch out" not in lines[second_idx]

    def test_console_streaming_renderer_tool_output_ends_reasoning(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)

        renderer.on_event({"type": "reasoning_delta", "content": "checking state"})
        assert "└" not in console.export_text(clear=False)
        renderer.on_event({"type": "tool_output", "name": "search", "output_len": 12})
        renderer.close()

        out = console.export_text()
        assert out.index("└") < out.index("Tool output received")

    def test_console_streaming_renderer_agent_prefix(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        # The prefix is escaped so an agent name carrying markup cannot break printing.
        assert renderer._agent_prefix({"agent_name": "worker"}) == "\\[worker] "
        assert renderer._agent_prefix({"agent_name": "a[/b]c"}) == "[a\\[/b]c] "
        assert renderer._agent_prefix({"agent_name": ""}) == ""
        assert renderer._agent_prefix({"agent_name": None}) == ""
        assert renderer._agent_prefix({}) == ""

    def test_reasoning_delta_with_closing_tag_does_not_crash(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        renderer.on_event({"type": "reasoning_delta", "content": "check [/bold] tag\nand [red]unclosed"})
        renderer.close()
        out = console.export_text()
        assert "[/bold]" in out
        assert "[red]unclosed" in out

    def test_error_and_warning_content_does_not_crash(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        renderer.on_event({"type": "error", "content": "bad [/red] markup [bold"})
        renderer.on_event({"type": "warning", "content": "warn [/yellow] markup [italic"})
        renderer.close()
        out = console.export_text()
        assert "[/red]" in out
        assert "[/yellow]" in out

    def test_tool_call_with_markup_in_name_does_not_crash(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        renderer = ConsoleStreamingRenderer(console=console)
        renderer.on_event({"type": "tool_call", "name": "tool[/yellow][bold]", "agent_name": "sub[/yellow]"})
        renderer.close()
        out = console.export_text()
        assert "tool[/yellow][bold]" in out

    async def test_stream_agent_events_pipeline(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            yield {"type": "text_delta", "content": "Hello"}
            yield {"type": "tool_call", "name": "search"}
            yield {"type": "text_delta", "content": "World"}

        mock_runtime.run_streamed = fake_stream

        renderer = DummyRenderer()
        completed = await stream_agent_events(mock_runtime, "test prompt", renderer)

        assert completed is True
        assert renderer.closed
        types = [e["type"] for e in renderer.events]
        assert types == ["text_delta", "tool_call", "text_delta"]

    async def test_stream_agent_events_error_returns_false(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            yield {"type": "text_delta", "content": "Partial"}
            yield {"type": "error", "content": "Model crashed"}

        mock_runtime.run_streamed = fake_stream
        renderer = DummyRenderer()
        completed = await stream_agent_events(mock_runtime, "p", renderer)

        assert completed is False
        assert renderer.closed
        assert renderer.errors == [{"type": "error", "content": "Model crashed"}]

    async def test_stream_agent_events_closes_generator_on_renderer_exception(self) -> None:
        mock_runtime = MagicMock()
        closed = False

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            nonlocal closed
            _ = pinned_skills
            try:
                yield {"type": "text_delta", "content": "first"}
                yield {"type": "text_delta", "content": "second"}
            finally:
                closed = True

        mock_runtime.run_streamed = fake_stream

        class FailingRenderer(DummyRenderer):
            def on_text_delta(self, event: dict[str, Any]) -> None:
                _ = event
                raise RuntimeError("render failed")

        renderer = FailingRenderer()
        with pytest.raises(RuntimeError, match="render failed"):
            await stream_agent_events(mock_runtime, "p", renderer)

        assert closed
        assert renderer.closed

    async def test_run_non_interactive_uses_provided_console(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            yield {"type": "text_delta", "content": "Done!"}

        mock_runtime.run_streamed = fake_stream
        console = Console(file=io.StringIO(), record=True)
        completed = await run_non_interactive(mock_runtime, "hello", console=console)

        assert completed is True
        assert "Done!" in console.export_text()


class TestInterruptHandling(unittest.IsolatedAsyncioTestCase):
    """Tests for graceful interrupt handling (approval prompts and non-interactive mode)."""

    @staticmethod
    def _make_renderer() -> tuple[ConsoleStreamingRenderer, Console]:
        console = Console(file=io.StringIO(), record=True, force_terminal=False)
        return ConsoleStreamingRenderer(console=console), console

    @staticmethod
    @contextmanager
    def _mock_tty_input(
        *,
        isatty: bool = True,
        answers: Sequence[str] | None = None,
        side_effect: BaseException | type[BaseException] | Callable[[], str] | None = None,
    ) -> Iterator[None]:
        fake_stdin = SimpleNamespace(isatty=lambda: isatty)
        with patch("ollama_agent.streaming.console_renderer.sys.stdin", new=fake_stdin):
            if answers is not None:
                with patch("builtins.input", side_effect=iter(answers)):
                    yield
            elif side_effect is not None:
                with patch("builtins.input", side_effect=side_effect):
                    yield
            else:
                yield

    @staticmethod
    def _interrupt_event(
        *,
        interrupt_id: str = "intr-1",
        tool_name: str = "execute",
        args: dict[str, Any] | None = None,
        allowed: list[str] | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"name": tool_name, "args": args if args is not None else {"command": "ls"}}
        if description:
            req["description"] = description
        value: dict[str, Any] = {"action_requests": [req]}
        if allowed is not None:
            value["review_configs"] = [{"action_name": tool_name, "allowed_decisions": allowed}]
        return {
            "type": "interrupt",
            "interrupts": [SimpleNamespace(id=interrupt_id, value=value)],
        }

    async def test_non_interactive_stdin_returns_none_with_hint(self) -> None:
        renderer, console = self._make_renderer()
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="i1",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": {"command": "ls"}},
                            {"name": "ask_user", "args": {"question": "Which env?"}},
                        ],
                        "review_configs": [
                            {"action_name": "execute", "allowed_decisions": ["approve", "edit", "reject"]},
                            {"action_name": "ask_user", "allowed_decisions": ["respond"]},
                        ],
                    },
                ),
                SimpleNamespace(id="i2", value={"prompt": "Confirm deploy"}),
            ],
        }
        with self._mock_tty_input(isatty=False):
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result is None
        out = console.export_text()
        assert "--yolo" in out
        assert "Which env?" in out
        assert "Confirm deploy" in out

    async def test_approval_choices(self) -> None:
        runtime = MagicMock()
        runtime.auto_approved_tools = set()
        event = self._interrupt_event(allowed=["approve", "edit", "reject"])

        cases: list[tuple[list[str], dict[str, Any] | None, bool]] = [
            (["y"], {"intr-1": {"decisions": [{"type": "approve"}]}}, False),
            (["n"], {"intr-1": {"decisions": [{"type": "reject"}]}}, False),
            (["r", "Too risky"], {"intr-1": {"decisions": [{"type": "reject", "message": "Too risky"}]}}, False),
            (["r", "   "], {"intr-1": {"decisions": [{"type": "reject"}]}}, False),
            (["a"], {"intr-1": {"decisions": [{"type": "approve"}]}}, True),
            (["c"], None, False),
            (["w", "c"], None, False),
        ]
        for answers, expected, should_auto_approve in cases:
            with self.subTest(answers=answers), self._mock_tty_input(answers=answers):
                renderer, _ = self._make_renderer()
                runtime.auto_approved_tools.clear()
                result = await renderer.handle_interrupt(event, runtime)
                assert result == expected
                assert ("execute" in runtime.auto_approved_tools) == should_auto_approve

    async def test_edit_command_and_empty_cancel(self) -> None:
        runtime = MagicMock()
        runtime.auto_approved_tools = set()
        event = self._interrupt_event(
            tool_name="execute",
            args={"command": "rm -rf build"},
            allowed=["approve", "edit", "reject"],
        )
        # First 'e' then empty string cancels edit back to menu; second 'e' supplies new command.
        with self._mock_tty_input(answers=["e", "", "e", "ls -la"]):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, runtime)

        assert result == {
            "intr-1": {
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {"name": "execute", "args": {"command": "ls -la"}},
                    }
                ]
            }
        }

    async def test_edit_json_validation_and_empty_cancel(self) -> None:
        runtime = MagicMock()
        runtime.auto_approved_tools = set()
        event = self._interrupt_event(
            tool_name="write_file",
            args={"file_path": "/a.txt", "content": "old"},
            allowed=["approve", "edit", "reject"],
        )
        # 1) 'e' -> bad JSON -> list JSON -> empty cancel back to menu
        # 2) 'e' -> valid JSON object
        answers = [
            "e",
            "{not json}",
            "[1, 2]",
            "",
            "e",
            '{"file_path": "/b.txt", "content": "new"}',
        ]
        with self._mock_tty_input(answers=answers):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(event, runtime)

        out = console.export_text()
        assert "Invalid JSON" in out
        assert "JSON object" in out
        assert result == {
            "intr-1": {
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {
                            "name": "write_file",
                            "args": {"file_path": "/b.txt", "content": "new"},
                        },
                    }
                ]
            }
        }

    async def test_respond_mode_for_ask_user_and_non_ask_user_tool(self) -> None:
        event = self._interrupt_event(
            tool_name="ask_user",
            args={"question": "Deploy to staging or prod?"},
            allowed=["respond"],
            description="[agent:deployer]",
        )
        # Empty Enter loops with error instead of aborting, then accepts the valid answer
        with self._mock_tty_input(answers=["   ", "staging"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())

        assert result == {"intr-1": {"decisions": [{"type": "respond", "message": "staging"}]}}
        out = console.export_text()
        assert "[deployer]" in out
        assert "Deploy to staging or prod?" in out
        assert "Response cannot be empty" in out

        # EOF in respond mode cancels cleanly
        with self._mock_tty_input(side_effect=EOFError):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result is None

        # Non-ask_user tool with ["respond"] displays tool name and formatted arguments
        non_ask_event = self._interrupt_event(
            tool_name="fetch_secret",
            args={"key": "api_token"},
            allowed=["respond"],
        )
        with self._mock_tty_input(answers=["redacted-value"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(non_ask_event, MagicMock())
        assert result == {"intr-1": {"decisions": [{"type": "respond", "message": "redacted-value"}]}}
        out_non_ask = console.export_text()
        assert "fetch_secret" in out_non_ask
        assert "api_token" in out_non_ask

    async def test_mixed_respond_option_in_cli_menu(self) -> None:
        event = self._interrupt_event(
            tool_name="lookup_user",
            args={"id": 42},
            allowed=["approve", "reject", "respond"],
        )
        with self._mock_tty_input(answers=["d", "   ", "manual override"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())

        assert result == {"intr-1": {"decisions": [{"type": "respond", "message": "manual override"}]}}
        out = " ".join(console.export_text().split())
        assert "Respond directly (d)" in out
        assert "Response cannot be empty" in out

    async def test_cancel_on_second_step_does_not_leak_auto_approved_tools(self) -> None:
        runtime = MagicMock()
        runtime.auto_approved_tools = set()
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="intr-batch",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": {"command": "echo 1"}},
                            {"name": "delete", "args": {"file_path": "/workspace/x"}},
                        ],
                        "review_configs": [
                            {"action_name": "execute", "allowed_decisions": ["approve", "reject"]},
                            {"action_name": "delete", "allowed_decisions": ["approve", "reject"]},
                        ],
                    },
                )
            ],
        }
        # Step 1: allow execute; Step 2: cancel -> execute MUST NOT leak into auto_approved_tools
        with self._mock_tty_input(answers=["a", "c"]):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, runtime)

        assert result is None
        assert runtime.auto_approved_tools == set()

    async def test_custom_payload_json_plain_text_none_and_non_serializable(self) -> None:
        event = {"type": "interrupt", "interrupts": [SimpleNamespace(id="custom-1", value="Approve migration?")]}
        with self._mock_tty_input(answers=['{"approved": true}']):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result == {"custom-1": {"approved": True}}

        with self._mock_tty_input(answers=["plain reply"]):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result == {"custom-1": "plain reply"}

        # Scalar-looking strings must stay strings instead of being silently coerced by json.loads
        with self._mock_tty_input(answers=["123"]):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result == {"custom-1": "123"}

        # Non-JSON-serializable custom payload (e.g. Path) formats cleanly via default=str
        non_json_event = {
            "type": "interrupt",
            "interrupts": [SimpleNamespace(id="custom-path", value={"target": Path("/var/data/file.txt")})],
        }
        with self._mock_tty_input(answers=["ok"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(non_json_event, MagicMock())
        assert result == {"custom-path": "ok"}
        assert "/var/data/file.txt" in console.export_text()

        # interrupt(None) still prompts as custom interrupt
        none_event = {"type": "interrupt", "interrupts": [SimpleNamespace(id="custom-none", value=None)]}
        with self._mock_tty_input(answers=["confirmed"]):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(none_event, MagicMock())
        assert result == {"custom-none": "confirmed"}

        with self._mock_tty_input(side_effect=EOFError):
            renderer, _ = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())
        assert result is None

    async def test_sequential_multi_action_and_parallel_interrupts(self) -> None:
        runtime = MagicMock()
        runtime.auto_approved_tools = set()
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="intr-a",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": {"command": "echo 1"}, "description": "[agent:worker-a]"},
                            {"name": "delete", "args": {"file_path": "/workspace/x"}},
                        ],
                        "review_configs": [
                            {"action_name": "execute", "allowed_decisions": ["approve", "edit", "reject"]},
                            {"action_name": "delete", "allowed_decisions": ["approve", "reject"]},
                        ],
                    },
                ),
                SimpleNamespace(
                    id="intr-b",
                    value={
                        "action_requests": [
                            {
                                "name": "write_file",
                                "args": {"file_path": "/out.txt"},
                                "description": "[agent:worker-b]",
                            }
                        ],
                        "review_configs": [
                            {"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]}
                        ],
                    },
                ),
            ],
        }
        # Step 1: allow execute; Step 2: reject delete with reason; Step 3: approve write_file
        with self._mock_tty_input(answers=["a", "r", "Keep temp file", "y"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(event, runtime)

        assert result == {
            "intr-a": {
                "decisions": [
                    {"type": "approve"},
                    {"type": "reject", "message": "Keep temp file"},
                ]
            },
            "intr-b": {"decisions": [{"type": "approve"}]},
        }
        assert "execute" in runtime.auto_approved_tools
        out = console.export_text()
        assert "(1/3)" in out
        assert "(2/3)" in out
        assert "(3/3)" in out
        assert "[worker-a]" in out
        assert "[worker-b]" in out

    async def test_disallowed_shortcut_is_filtered_and_rejected(self) -> None:
        event = self._interrupt_event(allowed=["approve", "reject"])
        with self._mock_tty_input(answers=["e", "y"]):
            renderer, console = self._make_renderer()
            result = await renderer.handle_interrupt(event, MagicMock())

        assert result == {"intr-1": {"decisions": [{"type": "approve"}]}}
        out = console.export_text()
        assert "Edit arguments (e)" not in out
        assert "Invalid choice" in out

    async def test_eof_at_prompt_returns_none(self) -> None:
        renderer, console = self._make_renderer()
        with self._mock_tty_input(side_effect=EOFError):
            result = await renderer.handle_interrupt(self._interrupt_event(), MagicMock())
        assert result is None
        assert "Cancelled" in console.export_text()

    async def test_keyboard_interrupt_at_prompt_propagates(self) -> None:
        """Ctrl-C delivered on the main thread while awaiting _prompt propagates to the caller."""
        renderer, _console = self._make_renderer()
        event = self._interrupt_event()
        runtime = MagicMock()
        with (
            self._mock_tty_input(),
            patch.object(renderer, "_prompt", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            await renderer.handle_interrupt(event, runtime)

    async def test_prompt_cancellation_does_not_raise_in_daemon_thread(self) -> None:
        """Cancelling _prompt before input() resolves must not trigger InvalidStateError."""
        real_thread = threading.Thread
        thread_errors: list[threading.ExceptHookArgs] = []

        for outcome in ("late-value", EOFError("closed")):
            with self.subTest(outcome=outcome):
                started = threading.Event()
                release = threading.Event()
                created: list[threading.Thread] = []

                def _capture_thread(
                    *args: Any,
                    _created: list[threading.Thread] = created,
                    **kwargs: Any,
                ) -> threading.Thread:
                    thread = real_thread(*args, **kwargs)
                    if kwargs.get("name") == "ollama-agent-approval":
                        _created.append(thread)
                    return thread

                def _blocking_input(
                    _started: threading.Event = started,
                    _release: threading.Event = release,
                    _outcome: str | BaseException = outcome,
                ) -> str:
                    _started.set()
                    _release.wait(timeout=2.0)
                    if isinstance(_outcome, BaseException):
                        raise _outcome
                    return _outcome

                with (
                    patch("ollama_agent.streaming.console_renderer.threading.Thread", side_effect=_capture_thread),
                    patch("builtins.input", side_effect=_blocking_input),
                    patch("threading.excepthook", side_effect=thread_errors.append),
                ):
                    task = asyncio.create_task(ConsoleStreamingRenderer._prompt())
                    started_ok = await asyncio.to_thread(started.wait, 2.0)
                    assert started_ok
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    release.set()
                    await asyncio.to_thread(created[-1].join, 2.0)
                    await asyncio.sleep(0)

                assert not created[-1].is_alive()
                assert thread_errors == []

    def test_prompt_closed_loop_does_not_raise_in_daemon_thread(self) -> None:
        """Late daemon-thread completion after the event loop closes suppresses RuntimeError."""
        real_thread = threading.Thread
        started = threading.Event()
        release = threading.Event()
        created: list[threading.Thread] = []
        thread_errors: list[threading.ExceptHookArgs] = []

        def _capture_thread(*args: Any, **kwargs: Any) -> threading.Thread:
            thread = real_thread(*args, **kwargs)
            if kwargs.get("name") == "ollama-agent-approval":
                created.append(thread)
            return thread

        def _blocking_input() -> str:
            started.set()
            release.wait(timeout=2.0)
            return "too-late"

        loop = asyncio.new_event_loop()
        try:
            with (
                patch("ollama_agent.streaming.console_renderer.threading.Thread", side_effect=_capture_thread),
                patch("builtins.input", side_effect=_blocking_input),
                patch("threading.excepthook", side_effect=thread_errors.append),
            ):

                async def _start_and_cancel() -> None:
                    task = asyncio.create_task(ConsoleStreamingRenderer._prompt())
                    started_ok = await asyncio.to_thread(started.wait, 2.0)
                    assert started_ok
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task

                loop.run_until_complete(_start_and_cancel())
                loop.close()
                release.set()
                created[-1].join(timeout=2.0)
        finally:
            if not loop.is_closed():
                loop.close()

        assert not created[-1].is_alive()
        assert thread_errors == []

    async def test_stream_agent_events_propagates_keyboard_interrupt(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            for _ in ():
                yield {}
            raise KeyboardInterrupt

        mock_runtime.run_streamed = fake_stream
        renderer = DummyRenderer()
        with pytest.raises(KeyboardInterrupt):
            await stream_agent_events(mock_runtime, "p", renderer)
        assert renderer.closed

    async def test_stream_agent_events_aborted_interrupt_returns_false(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            yield {"type": "interrupt", "interrupts": [SimpleNamespace(id="i1", value={"action_requests": []})]}

        mock_runtime.run_streamed = fake_stream
        renderer = DummyRenderer()
        with patch.object(renderer, "handle_interrupt", return_value=None):
            completed = await stream_agent_events(mock_runtime, "p", renderer)
        assert not completed

    async def test_stream_agent_events_propagates_renderer_exceptions(self) -> None:
        mock_runtime = MagicMock()

        async def fake_stream(
            _prompt: str, *, pinned_skills: Sequence[str] = ()
        ) -> AsyncGenerator[dict[str, Any], None]:
            _ = pinned_skills
            yield {"type": "interrupt", "interrupts": [SimpleNamespace(id="i1", value={"action_requests": []})]}

        mock_runtime.run_streamed = fake_stream

        class BrokenRenderer(DummyRenderer):
            async def handle_interrupt(self, _event: dict[str, Any], _runtime: object) -> dict[str, Any] | None:
                raise ValueError("boom")

        renderer = BrokenRenderer()
        with pytest.raises(ValueError):
            await stream_agent_events(mock_runtime, "p", renderer)
        assert renderer.closed

    async def test_stream_agent_events_forwards_pinned_skills_only_on_initial_run(self) -> None:
        mock_runtime = MagicMock()
        calls: list[tuple[object, dict[str, Any]]] = []

        async def fake_stream(prompt: object, **kwargs: Any) -> AsyncGenerator[dict[str, Any], None]:
            calls.append((prompt, dict(kwargs)))
            if len(calls) == 1:
                yield self._interrupt_event()
            else:
                yield {"type": "text_delta", "content": "Resumed output"}

        mock_runtime.run_streamed = fake_stream
        renderer = DummyRenderer()
        resume_map = {"intr-1": {"decisions": [{"type": "approve"}]}}
        with patch.object(renderer, "handle_interrupt", return_value=resume_map):
            completed = await stream_agent_events(
                mock_runtime,
                "Create a skill",
                renderer,
                pinned_skills=("skill-creator",),
            )

        assert completed
        assert renderer.closed
        assert len(calls) == 2
        assert calls[0] == ("Create a skill", {"pinned_skills": ("skill-creator",)})
        assert isinstance(calls[1][0], Command)
        assert calls[1][0].resume == resume_map
        assert calls[1][1] == {"pinned_skills": ()}


class TestParseInterrupts(unittest.TestCase):
    """Tests for parse_interrupts payload decoding."""

    def test_single_and_review_configs(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="intr-1",
                    value={
                        "action_requests": [
                            {
                                "name": "execute",
                                "args": {"command": "ls"},
                                "description": "Tool execution requires approval\n\nTool: execute",
                            }
                        ],
                        "review_configs": [
                            {"action_name": "execute", "allowed_decisions": ["approve", "edit", "reject"]}
                        ],
                    },
                )
            ],
        }
        groups = parse_interrupts(event)
        assert len(groups) == 1
        assert groups[0].interrupt_id == "intr-1"
        assert groups[0].custom_payload is None
        assert groups[0].actions == (
            PendingAction(
                name="execute",
                args={"command": "ls"},
                allowed_decisions=("approve", "edit", "reject"),
                description="",
                agent_name=None,
            ),
        )

    def test_batched_actions_and_agent_extraction(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": (
                SimpleNamespace(
                    id="batch-1",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": {"command": "pwd"}, "description": "[agent:coder]"},
                            {"name": "delete", "args": {"file_path": "/a"}, "description": "Deletes file"},
                        ],
                    },
                ),
            ),
        }
        groups = parse_interrupts(event)
        assert len(groups) == 1
        assert groups[0].interrupt_id == "batch-1"
        a1, a2 = groups[0].actions
        assert a1.agent_name == "coder"
        assert a1.description == ""
        assert a1.allowed_decisions == ("approve", "reject")
        assert a2.agent_name is None
        assert a2.description == "Deletes file"

    def test_parallel_interrupts_preserve_distinct_ids(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(id="id-1", value={"action_requests": [{"name": "execute", "args": {"command": "a"}}]}),
                SimpleNamespace(
                    id="id-2",
                    value={"action_requests": [{"name": "write_file", "args": {"file_path": "/b"}}]},
                ),
            ],
        }
        groups = parse_interrupts(event)
        assert [g.interrupt_id for g in groups] == ["id-1", "id-2"]
        assert groups[0].actions[0].name == "execute"
        assert groups[1].actions[0].name == "write_file"

    def test_custom_payload_none_and_empty_action_requests(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(id="c-1", value={"question": "Proceed?"}),
                SimpleNamespace(id="c-none", value=None),
                SimpleNamespace(id="act-empty", value={"action_requests": []}),
            ],
        }
        groups = parse_interrupts(event)
        assert groups == [
            InterruptGroup(interrupt_id="c-1", actions=(), custom_payload={"question": "Proceed?"}, is_custom=True),
            InterruptGroup(interrupt_id="c-none", actions=(), custom_payload=None, is_custom=True),
            InterruptGroup(interrupt_id="act-empty", actions=(), custom_payload=None, is_custom=False),
        ]
        assert build_resume_payload(groups, ["yes", "ack", []]) == {
            "c-1": "yes",
            "c-none": "ack",
            "act-empty": {"decisions": []},
        }
        assert parse_interrupts({"type": "interrupt", "interrupts": []}) == []

    def test_agent_badge_and_bracketed_descriptions(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="desc-1",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": {}, "description": "[destructive]"},
                            {"name": "execute", "args": {}, "description": "[WARNING] Destructive [prod]"},
                            {"name": "execute", "args": {}, "description": "[optional note]"},
                            {"name": "execute", "args": {}, "description": "[bad[nested]]"},
                            {"name": "execute", "args": {}, "description": "[agent:researcher]"},
                            {"name": "execute", "args": {}, "description": "[agent:code reviewer]"},
                            {"name": "execute", "args": {}, "description": "[agent:code reviewer] Runs git diff"},
                            {
                                "name": "execute",
                                "args": {},
                                "description": "[agent:worker-1] Tool execution requires approval\n\nTool: execute",
                            },
                        ]
                    },
                )
            ],
        }
        actions = parse_interrupts(event)[0].actions
        expected = [
            (None, "[destructive]"),
            (None, "[WARNING] Destructive [prod]"),
            (None, "[optional note]"),
            (None, "[bad[nested]]"),
            ("researcher", ""),
            ("code reviewer", ""),
            ("code reviewer", "Runs git diff"),
            ("worker-1", ""),
        ]
        assert [(a.agent_name, a.description) for a in actions] == expected

    def test_positional_review_configs_dedup_and_null_args(self) -> None:
        event = {
            "type": "interrupt",
            "interrupts": [
                SimpleNamespace(
                    id="pos-1",
                    value={
                        "action_requests": [
                            {"name": "execute", "args": None},
                            {"name": "execute", "args": {"command": "ls"}},
                            {"name": "ask_user", "args": {"question": "Hi?"}},
                        ],
                        "review_configs": [
                            {"action_name": "execute", "allowed_decisions": ["approve", "reject"]},
                            {"action_name": "execute", "allowed_decisions": ["approve", "edit", "reject"]},
                            {"action_name": "ask_user", "allowed_decisions": ["respond", "respond"]},
                        ],
                    },
                )
            ],
        }
        a1, a2, a3 = parse_interrupts(event)[0].actions
        assert a1.args == {}
        assert a1.allowed_decisions == ("approve", "reject")
        assert a2.allowed_decisions == ("approve", "edit", "reject")
        assert a3.allowed_decisions == ("respond",)


class TestBuildDecisionAndResumePayload(unittest.TestCase):
    """Tests for shared HITL helpers (approval options, decisions, execute args, custom replies)."""

    def setUp(self) -> None:
        self.action = PendingAction(
            name="execute",
            args={"command": "ls"},
            allowed_decisions=("approve", "edit", "reject"),
        )

    def test_build_approval_options_canonical_order_and_labels(self) -> None:
        all_allowed = PendingAction(
            name="execute",
            args={"command": "ls"},
            allowed_decisions=("respond", "reject", "edit", "approve"),
        )
        options = build_approval_options(all_allowed)
        assert options == [
            ApprovalOption("y", "approve", "Approve (y)", "approve"),
            ApprovalOption("e", "edit", "Edit arguments (e)", "edit"),
            ApprovalOption("n", "reject", "Reject (n)", "reject"),
            ApprovalOption("r", "reject_reason", "Reject with reason (r)", "reason"),
            ApprovalOption("d", "respond", "Respond directly (d)", "respond"),
            ApprovalOption("a", "allow", "Allow 'execute' for session (a)", "allow"),
            ApprovalOption("c", "cancel", "Cancel (c)", "cancel"),
        ]

        unnamed = PendingAction(name="", args={}, allowed_decisions=("approve",))
        assert build_approval_options(unnamed) == [
            ApprovalOption("y", "approve", "Approve (y)", "approve"),
            ApprovalOption("a", "allow", "Allow Session (a)", "allow"),
            ApprovalOption("c", "cancel", "Cancel (c)", "cancel"),
        ]

        empty = PendingAction(name="noop", args={}, allowed_decisions=())
        assert build_approval_options(empty) == [ApprovalOption("c", "cancel", "Cancel (c)", "cancel")]

    def test_extract_execute_command(self) -> None:
        assert extract_execute_command(self.action) == ("ls", {})

        with_extra = PendingAction(
            name="execute",
            args={"command": "pytest", "timeout": 30},
            allowed_decisions=("approve", "reject"),
        )
        assert extract_execute_command(with_extra) == ("pytest", {"timeout": 30})

        without_cmd = PendingAction(name="execute", args={"timeout": 5}, allowed_decisions=("approve",))
        assert extract_execute_command(without_cmd) == (None, {"timeout": 5})

        non_exec = PendingAction(
            name="write_file",
            args={"file_path": "/a.txt", "command": "ignored"},
            allowed_decisions=("approve",),
        )
        assert extract_execute_command(non_exec) == (None, {"file_path": "/a.txt", "command": "ignored"})

    def test_parse_custom_reply(self) -> None:
        assert parse_custom_reply('  {"approved": true, "n": 2}  ') == {"approved": True, "n": 2}
        assert parse_custom_reply(' [1, "a"] ') == [1, "a"]
        assert parse_custom_reply("123") == "123"
        assert parse_custom_reply("true") == "true"
        assert parse_custom_reply("false") == "false"
        assert parse_custom_reply("null") == "null"
        assert parse_custom_reply('"quoted"') == '"quoted"'
        assert parse_custom_reply("{invalid json") == "{invalid json"
        assert parse_custom_reply("  plain reply  ") == "plain reply"
        assert parse_custom_reply("") == ""

    def test_approve_and_allow(self) -> None:
        assert build_decision(self.action, "approve") == {"type": "approve"}
        assert build_decision(self.action, "allow") == {"type": "approve"}

    def test_reject_without_and_with_reason(self) -> None:
        assert build_decision(self.action, "reject") == {"type": "reject"}
        assert build_decision(self.action, "reject", reason="   ") == {"type": "reject"}
        assert build_decision(self.action, "reject", reason="  Do not run  ") == {
            "type": "reject",
            "message": "Do not run",
        }

    def test_edit_validation(self) -> None:
        decision = build_decision(self.action, "edit", edited_args={"command": "pwd"})
        assert decision == {"type": "edit", "edited_action": {"name": "execute", "args": {"command": "pwd"}}}
        with pytest.raises(ValueError, match="edited_args"):
            build_decision(self.action, "edit")
        non_dict_args: Any = ["not", "a", "dict"]
        with pytest.raises(ValueError, match="edited_args"):
            build_decision(self.action, "edit", edited_args=non_dict_args)

    def test_respond_and_empty_validation(self) -> None:
        ask_action = PendingAction(name="ask_user", args={"question": "Env?"}, allowed_decisions=("respond",))
        assert build_decision(ask_action, "respond", response_text="  staging  ") == {
            "type": "respond",
            "message": "staging",
        }
        with pytest.raises(ValueError, match="response_text"):
            build_decision(ask_action, "respond", response_text="")
        with pytest.raises(ValueError, match="response_text"):
            build_decision(ask_action, "respond", response_text="   ")

    def test_disallowed_and_unknown_decisions_raise(self) -> None:
        restricted = PendingAction(name="delete", args={}, allowed_decisions=("approve", "reject"))
        with pytest.raises(ValueError, match="not allowed"):
            build_decision(restricted, "edit", edited_args={})
        with pytest.raises(ValueError, match="not allowed"):
            build_decision(restricted, "respond", response_text="hi")

        respond_only = PendingAction(name="ask_user", args={}, allowed_decisions=("respond",))
        for disallowed in ("approve", "allow", "reject"):
            with pytest.raises(ValueError, match="not allowed"):
                build_decision(respond_only, disallowed)

        with pytest.raises(ValueError, match="Unknown action"):
            build_decision(self.action, "unknown")

    def test_build_resume_payload(self) -> None:
        g1 = InterruptGroup(interrupt_id="i-1", actions=(self.action,))
        g2 = InterruptGroup(interrupt_id="i-2", custom_payload="Confirm?", is_custom=True)
        g3 = InterruptGroup(interrupt_id="i-3", custom_payload=None, is_custom=True)
        payload = build_resume_payload([g1, g2, g3], [[{"type": "approve"}], "yes", "ack"])
        assert payload == {
            "i-1": {"decisions": [{"type": "approve"}]},
            "i-2": "yes",
            "i-3": "ack",
        }
