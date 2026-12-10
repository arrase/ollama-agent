"""Console streaming renderer for CLI output."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.padding import Padding

from ..agent import AgentRuntime
from ..i18n import _
from .base import StreamingRenderer
from .interrupts import (
    InterruptGroup,
    PendingAction,
    build_decision,
    build_resume_payload,
    parse_interrupts,
)

_CANCELLED = object()


class ConsoleStreamingRenderer(StreamingRenderer):
    """Renderer for streaming to the console."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self.live = Live(console=console, refresh_per_second=10)
        self._text: list[str] = []
        self._banner_shown = False
        self._reasoning = False
        self._live_active = False

    def _toggle_live(self, *, start: bool) -> None:
        if start and not self._live_active:
            self.live.start()
            self._live_active = True
        elif not start and self._live_active:
            self.live.stop()
            self._live_active = False
            self._text.clear()

    def _end_reasoning(self) -> None:
        if self._reasoning:
            self._reasoning = False
            self.console.print("\n  [dim magenta]└──────────────────────────────────[/dim magenta]\n")

    def on_text_delta(self, event: dict[str, Any]) -> None:
        self._end_reasoning()
        if not self._banner_shown:
            self.console.print(f"  [bold green]🤖 {_('Assistant')}[/bold green]")
            self._banner_shown = True
        self._toggle_live(start=True)
        self._text.append(event["content"])
        self.live.update(Padding(Markdown("".join(self._text)), (0, 0, 0, 4)))

    def on_reasoning_delta(self, event: dict[str, Any]) -> None:
        content = event["content"]
        if not content:
            return
        if not self._reasoning:
            self._toggle_live(start=False)
            self.console.print(f"\n  [bold magenta]🧠 {_('Thinking')}[/bold magenta]")
            self.console.print("  [dim magenta]│[/dim magenta] ", end="")
            self._reasoning = True

        parts = content.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                self.console.print("\n  [dim magenta]│[/dim magenta] ", end="")
            if part:
                self.console.print(escape(part), end="", style="dim italic magenta")

    def _agent_prefix(self, event: dict[str, Any]) -> str:
        agent = event.get("agent_name")
        return escape(f"[{agent}] ") if agent else ""

    def on_tool_call(self, event: dict[str, Any]) -> None:
        self._end_reasoning()
        self._toggle_live(start=False)
        prefix = self._agent_prefix(event)
        tool_msg = escape(_("Calling tool: {tool_name}", tool_name=str(event["name"])))
        self.console.print(f"  [yellow]✦ {prefix}{tool_msg}[/yellow]")

    def on_tool_output(self, event: dict[str, Any]) -> None:
        self._toggle_live(start=False)
        prefix = self._agent_prefix(event)
        suffix = f" ({_('{output_len} chars', output_len=event['output_len'])})"
        self.console.print(f"  [dim cyan]✓ {prefix}{_('Tool output received')}{suffix}[/dim cyan]\n")

    def on_error(self, event: dict[str, Any]) -> None:
        self._end_reasoning()
        self._toggle_live(start=False)
        self.console.print(f"  [red]❌ {_('Error:')} {escape(str(event['content']))}[/red]")

    def on_warning(self, event: dict[str, Any]) -> None:
        self._end_reasoning()
        self._toggle_live(start=False)
        self.console.print(f"  [yellow]⚠ {_('Warning:')} {escape(str(event['content']))}[/yellow]")

    @staticmethod
    async def _prompt() -> str:
        """Read one line on a daemon thread so Ctrl-C can never block interpreter shutdown.

        ``asyncio.to_thread`` uses the default ThreadPoolExecutor, whose workers are joined
        (without timeout) at exit, so a pending ``input()`` there hangs the whole process.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()

        def _read() -> None:
            # Every input() failure is forwarded to the awaiting coroutine. KeyboardInterrupt
            # is listed explicitly instead of catching BaseException, which would also swallow
            # SystemExit and stop the interpreter from unwinding.
            try:
                value = input()
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(future.set_exception, exc)
            except KeyboardInterrupt as exc:
                loop.call_soon_threadsafe(future.set_exception, exc)
            else:
                loop.call_soon_threadsafe(future.set_result, value)

        threading.Thread(target=_read, daemon=True, name="ollama-agent-approval").start()
        return await future

    @staticmethod
    def _count_steps(groups: list[InterruptGroup]) -> int:
        return sum(1 if g.is_custom else len(g.actions) for g in groups)

    @staticmethod
    def _format_args(action: PendingAction) -> str:
        if action.name == "execute" and list(action.args) == ["command"]:
            return f"$ {action.args['command']}"
        return json.dumps(action.args, ensure_ascii=False, default=str)

    @staticmethod
    def _available_options(allowed: set[str]) -> tuple[list[str], list[str]]:
        labels: list[str] = []
        keys: list[str] = []
        if "approve" in allowed:
            labels.append(_("Approve (y)"))
            keys.append("y")
        if "edit" in allowed:
            labels.append(_("Edit (e)"))
            keys.append("e")
        if "respond" in allowed:
            labels.append(_("Respond directly (d)"))
            keys.append("d")
        if "reject" in allowed:
            labels.append(_("Reject (n)"))
            keys.append("n")
            labels.append(_("Reject with reason (r)"))
            keys.append("r")
        if "approve" in allowed:
            labels.append(_("Allow Session (a)"))
            keys.append("a")
        labels.append(_("Cancel (c)"))
        keys.append("c")
        return labels, keys

    def _print_action_details(self, action: PendingAction, *, step: int, total: int) -> None:
        progress = f" ({step}/{total})" if total > 1 else ""
        badge = f" {escape(f'[{action.agent_name}]')}" if action.agent_name else ""
        self.console.print(f"\n  [bold yellow]⚠ {_('Sensitive Tool Approval Required')}{progress}{badge}[/bold yellow]")
        self.console.print(f"  {_('Tool:')} [bold]{escape(action.name)}[/bold]")
        if action.description:
            self.console.print(f"  {_('Description')}: {escape(action.description)}")
        self.console.print(f"  {_('Arguments:')} {escape(self._format_args(action))}")

    def _print_respond_header(self, action: PendingAction, *, step: int, total: int) -> None:
        progress = f" ({step}/{total})" if total > 1 else ""
        badge = f" {escape(f'[{action.agent_name}]')}" if action.agent_name else ""
        self.console.print(f"\n  [bold cyan]💬 {_('Agent Question')}{progress}{badge}[/bold cyan]")
        if action.description:
            self.console.print(f"  {escape(action.description)}")
        question = str(action.args.get("question") or "").strip()
        if question:
            self.console.print(f"  {escape(question)}")
        else:
            self.console.print(f"  {_('Tool:')} [bold]{escape(action.name)}[/bold]")
            self.console.print(f"  {_('Arguments:')} {escape(self._format_args(action))}")

    def _print_custom_header(self, payload: object, *, step: int, total: int) -> None:
        progress = f" ({step}/{total})" if total > 1 else ""
        self.console.print(f"\n  [bold cyan]💬 {_('Input Required')}{progress}[/bold cyan]")
        if isinstance(payload, (dict, list)):
            rendered = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
        else:
            rendered = str(payload)
        self.console.print(f"  {escape(rendered)}")

    def _print_non_tty_abort(self, groups: list[InterruptGroup]) -> None:
        total = self._count_steps(groups)
        step = 0
        for group in groups:
            if group.is_custom:
                step += 1
                self._print_custom_header(group.custom_payload, step=step, total=total)
                continue
            for action in group.actions:
                step += 1
                if set(action.allowed_decisions) == {"respond"}:
                    self._print_respond_header(action, step=step, total=total)
                else:
                    self._print_action_details(action, step=step, total=total)
        hint = _(
            "Cannot request tool approval in a non-interactive session. "
            "Re-run with -y (--yolo) to auto-approve sensitive tools."
        )
        self.console.print(f"  [red]❌ {hint}[/red]")

    async def _read_respond_decision(self, action: PendingAction) -> dict[str, Any]:
        while True:
            self.console.print(f"  {_('Answer:')} ", end="")
            self.console.file.flush()
            answer = (await self._prompt()).strip()
            if answer:
                return build_decision(action, "respond", response_text=answer)
            self.console.print(f"  [red]{_('Response cannot be empty.')}[/red]")

    async def _prompt_respond(self, action: PendingAction, *, step: int, total: int) -> dict[str, Any] | None:
        self._print_respond_header(action, step=step, total=total)
        try:
            return await self._read_respond_decision(action)
        except EOFError:
            return None

    async def _prompt_edit_args(self, action: PendingAction) -> dict[str, Any] | None:
        if action.name == "execute":
            self.console.print(f"  {_('New command (empty to cancel edit):')} ", end="")
            self.console.file.flush()
            new_cmd = (await self._prompt()).strip()
            return {**action.args, "command": new_cmd} if new_cmd else None

        current_json = json.dumps(action.args, indent=2, ensure_ascii=False, default=str)
        self.console.print(f"  {_('Current arguments (JSON):')}\n{escape(current_json)}")
        while True:
            self.console.print(f"  {_('New arguments as JSON object (empty to cancel edit):')} ", end="")
            self.console.file.flush()
            raw = (await self._prompt()).strip()
            if not raw:
                return None
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                self.console.print(f"  [red]{escape(_('Invalid JSON: {exc}', exc=str(exc)))}[/red]")
                continue
            if not isinstance(parsed, dict):
                self.console.print(f"  [red]{_('Arguments must be a JSON object.')}[/red]")
                continue
            return parsed

    async def _resolve_choice(
        self,
        action: PendingAction,
        choice: str,
        pending_allows: set[str],
    ) -> dict[str, Any] | None:
        if choice == "a":
            decision = build_decision(action, "allow")
            pending_allows.add(action.name)
            return decision
        if choice in ("y", "n"):
            return build_decision(action, "approve" if choice == "y" else "reject")
        if choice == "r":
            self.console.print(f"  {_('Reason:')} ", end="")
            self.console.file.flush()
            reason = (await self._prompt()).strip()
            return build_decision(action, "reject", reason=reason)
        if choice == "d":
            return await self._read_respond_decision(action)
        edited = await self._prompt_edit_args(action)
        return build_decision(action, "edit", edited_args=edited) if edited is not None else None

    async def _review_action(
        self,
        action: PendingAction,
        pending_allows: set[str],
        *,
        step: int,
        total: int,
    ) -> dict[str, Any] | None:
        if set(action.allowed_decisions) == {"respond"}:
            return await self._prompt_respond(action, step=step, total=total)

        self._print_action_details(action, step=step, total=total)
        labels, keys = self._available_options(set(action.allowed_decisions))
        prompt_msg = f"  {_('Choose action:')} {' / '.join(labels)}: "

        while True:
            self.console.print(prompt_msg, end="")
            self.console.file.flush()
            try:
                choice = (await self._prompt()).strip().lower()
                if choice == "c":
                    return None
                if choice not in keys:
                    invalid_msg = _("Invalid choice. Valid options: {options}", options=", ".join(keys))
                    self.console.print(f"  [red]{invalid_msg}[/red]")
                    continue
                decision = await self._resolve_choice(action, choice, pending_allows)
            except EOFError:
                return None
            if decision is not None:
                return decision

    async def _prompt_custom_interrupt(self, payload: object, *, step: int, total: int) -> object:
        self._print_custom_header(payload, step=step, total=total)
        self.console.print(f"  {_('Response:')} ", end="")
        self.console.file.flush()
        try:
            raw = (await self._prompt()).strip()
        except EOFError:
            return _CANCELLED
        try:
            parsed: object = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        return parsed

    async def handle_interrupt(self, event: dict[str, Any], runtime: AgentRuntime) -> dict[str, Any] | None:
        self._toggle_live(start=False)
        self._end_reasoning()

        groups = parse_interrupts(event)
        if not sys.stdin.isatty():
            self._print_non_tty_abort(groups)
            return None

        total = self._count_steps(groups)
        step = 0
        pending_allows: set[str] = set()
        responses: list[list[dict[str, Any]] | Any] = []

        for group in groups:
            if group.is_custom:
                step += 1
                reply = await self._prompt_custom_interrupt(group.custom_payload, step=step, total=total)
                if reply is _CANCELLED:
                    self.console.print(f"  [red]✗ {_('Cancelled')}[/red]\n")
                    return None
                responses.append(reply)
            else:
                group_decisions: list[dict[str, Any]] = []
                for action in group.actions:
                    step += 1
                    decision = await self._review_action(action, pending_allows, step=step, total=total)
                    if decision is None:
                        self.console.print(f"  [red]✗ {_('Cancelled')}[/red]\n")
                        return None
                    group_decisions.append(decision)
                responses.append(group_decisions)

        runtime.auto_approved_tools.update(pending_allows)
        return build_resume_payload(groups, responses)

    def close(self) -> None:
        self._end_reasoning()
        self._toggle_live(start=False)
        self.console.print()
