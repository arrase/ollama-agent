"""Interactive slash command handling and execution in the TUI."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import shlex
from collections.abc import Sequence
from typing import Any, Literal, Protocol, cast

from rich.console import Console
from rich.text import Text
from textual.containers import ScrollableContainer
from textual.content import Content

from ...agent.episodic_memory import HistoryError
from ...core.common import extract_text, is_pinned_skill_message
from ...i18n import _
from ...skills import build_skill_creator_prompt
from ...tasks import (
    TaskError,
    apply_task_settings,
    build_task_creator_prompt,
    parse_var_assignments,
    prepare_task_run,
)
from ..commands.dispatch import safe_call
from ..commands.registry import (
    CMD_CLEAR,
    CMD_CONTEXT,
    CMD_EFFORT,
    CMD_EXIT,
    CMD_MODEL,
    CMD_NEW,
    CMD_QUEUE,
    CMD_QUIT,
    CMD_RAG,
    CMD_SESSION,
    CMD_SKILL,
    CMD_STEALTH,
    CMD_TASK,
    CMD_YOLO,
    is_immediate_command,
)
from ..commands.sessions import export_session, resume_session
from .protocols import TUIAppProtocol
from .theme import ACCENT_CORAL, ACCENT_SKY
from .widgets.messages import AgentResponse, UserMessage

__all__ = ["run_slash_command"]


class CommandAppProtocol(TUIAppProtocol, Protocol):
    """App protocol including turn-rendering hooks required by slash commands."""

    def mount_turn_widgets(
        self, user_text: str, scroll: ScrollableContainer | None = None
    ) -> tuple[ScrollableContainer, AgentResponse]: ...

    def show_approval_panel(
        self,
        interrupt_event: dict[str, Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None: ...

    async def run_stream(
        self,
        prompt: str,
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
        *,
        pinned_skills: Sequence[str] = (),
        manage_generation_slot: bool = True,
    ) -> None: ...


_log = logging.getLogger(__name__)
_CHAT_SCROLL_ID = "#chat-scroll"
_MIN_SESSION_RESUME_ARGS = 2
_MIN_SCROLL_WIDTH = 10


def _split_command_line(cmd_line: str) -> list[str]:
    lex = shlex.shlex(cmd_line, posix=True)
    lex.whitespace_split = True
    lex.commenters = ""
    if os.name == "nt":
        lex.escape = ""
    try:
        return list(lex)
    except ValueError:
        return cmd_line.split()


def _make_command_console(app: CommandAppProtocol, scroll: ScrollableContainer) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    scroll_w = scroll.size.width if scroll.size.width > _MIN_SCROLL_WIDTH else app.size.width
    color_system = cast(
        Literal["auto", "standard", "256", "truecolor", "windows"] | None,
        app.repl.console.color_system,
    )
    console = Console(
        file=buf,
        width=max(40, scroll_w - 6),
        force_terminal=True,
        color_system=color_system,
    )
    return console, buf


def _mount_history_messages(scroll: ScrollableContainer, messages: Sequence[Any]) -> None:
    for msg in messages:
        if is_pinned_skill_message(msg):
            continue
        content = extract_text(msg.content)
        if not content:
            continue
        if msg.type in ("human", "user"):
            scroll.mount(UserMessage(content))
        elif msg.type in ("ai", "assistant"):
            scroll.mount(AgentResponse(initial_text=content))


async def _reset_to_new_session(app: CommandAppProtocol, scroll: ScrollableContainer) -> None:
    if app.is_approval_pending:
        app.dismiss_approval()
    await app.run_post_stream_cleanup()
    app.repl.start_new_session()
    await scroll.remove_children()
    app.sync_welcome(show=True)
    app.refresh_header()


async def _resume_slash_session(app: CommandAppProtocol, args: list[str], scroll: ScrollableContainer) -> None:
    if app.repl.runtime.stealth_mode:
        msg = _("Cannot resume saved sessions while stealth mode is active. Disable stealth mode first (/stealth off).")
        app.show_system_notice(Content.styled(f"✕ {msg}", f"bold {ACCENT_CORAL}"))
        return
    if len(args) < _MIN_SESSION_RESUME_ARGS:
        app.show_system_notice(Content.styled(f"✕ {_('Usage: /session resume <session_id>')}", f"bold {ACCENT_CORAL}"))
        return
    cmd_console, buf = _make_command_console(app, scroll)
    try:
        resolved = resume_session(cmd_console, args[1])
    except HistoryError as exc:
        app.show_system_notice(Content.styled(str(exc), "red"))
        return
    if not resolved:
        app.show_system_notice(Text.from_ansi(buf.getvalue().strip()))
        return

    messages = await app.repl.runtime.get_thread_messages(resolved)
    tokens = await app.repl.runtime.count_effective_tokens(resolved)
    # Must clear approvals before get_pending_interrupts, which seeds _paused_tool_call_ids.
    app.repl.runtime.reset_session_approvals()
    pending = await app.repl.runtime.get_pending_interrupts(resolved)

    if app.is_approval_pending:
        app.dismiss_approval()
    await app.run_post_stream_cleanup()
    app.repl.runtime.thread_id = resolved
    app.repl.runtime.last_context_tokens = tokens
    await scroll.remove_children()
    _mount_history_messages(scroll, messages)
    resumed_label = f"{resolved[:8]} ({resolved})"
    notice = _("Resumed session: {session_id}", session_id=resumed_label)
    app.show_system_notice(Content.styled(f"✓ {notice}", f"bold {ACCENT_SKY}"))
    app.refresh_header()
    if pending:
        agent_msg = AgentResponse()
        await scroll.mount(agent_msg)
        app.show_approval_panel({"type": "interrupt", "interrupts": pending}, scroll, agent_msg)
    app.sync_welcome(show=not scroll.children)
    app.deferred_scroll()


async def _export_slash_session(app: CommandAppProtocol, args: list[str], scroll: ScrollableContainer) -> None:
    cmd_console, buf = _make_command_console(app, scroll)
    try:
        out_file = await export_session(
            cmd_console,
            app.repl.runtime,
            app.repl.runtime.thread_id,
            output_path=args[1] if len(args) > 1 else None,
        )
    except HistoryError as exc:
        app.show_system_notice(Content.styled(str(exc), "red"))
        return
    if out_file:
        export_msg = _("Session exported to: {path}", path=out_file)
        app.show_system_notice(Content.styled(f"✓ {export_msg}", f"bold {ACCENT_SKY}"))
    else:
        app.show_system_notice(Text.from_ansi(buf.getvalue().strip()))


async def _handle_slash_session(
    app: CommandAppProtocol, cmd: str, args: list[str], scroll: ScrollableContainer
) -> bool:
    sub = args[0].lower() if args else ""
    if cmd in (CMD_CLEAR, CMD_NEW) or (cmd == CMD_SESSION and sub == "new"):
        await _reset_to_new_session(app, scroll)
        notice = _("New session started: {session_id}", session_id=app.repl.runtime.thread_id[:8])
        app.show_system_notice(Content.styled(f"✓ {notice}", f"bold {ACCENT_SKY}"))
        return True

    if cmd != CMD_SESSION or not args:
        return False

    if sub in ("resume", "switch"):
        await _resume_slash_session(app, args, scroll)
        return True

    if sub == "export":
        await _export_slash_session(app, args, scroll)
        return True

    return False


async def _run_creator_prompt(
    app: CommandAppProtocol,
    cmd_line: str,
    prompt_text: str,
    scroll: ScrollableContainer,
    *,
    skill_name: str,
) -> None:
    scroll, agent_msg = app.mount_turn_widgets(cmd_line, scroll)
    await app.run_stream(
        prompt_text,
        scroll,
        agent_msg,
        pinned_skills=(skill_name,),
        manage_generation_slot=False,
    )


def _parse_task_run_args(sub_args: list[str]) -> tuple[str | None, list[str], bool]:
    positional: list[str] = []
    var_args: list[str] = []
    yolo_requested = False
    idx = 0
    while idx < len(sub_args):
        arg = sub_args[idx]
        if arg in ("-y", "--yolo"):
            yolo_requested = True
        elif arg == "--var":
            if idx + 1 >= len(sub_args):
                raise TaskError(_("Usage: /task run <id> [-y]"))
            var_args.append(sub_args[idx + 1])
            idx += 1
        elif arg.startswith("--var="):
            var_args.append(arg.split("=", 1)[1])
        elif arg.startswith("-"):
            raise TaskError(_("Unknown option '{flag}'. Usage: /task run <id> [-y]", flag=arg))
        else:
            positional.append(arg)
        idx += 1
    if not positional:
        return None, var_args, yolo_requested
    return positional[0], [*var_args, *positional[1:]], yolo_requested


async def _handle_task_run(
    app: CommandAppProtocol,
    cmd_line: str,
    sub_args: list[str],
    scroll: ScrollableContainer,
) -> None:
    try:
        target_id, var_args, yolo_requested = _parse_task_run_args(sub_args)
    except TaskError as exc:
        app.show_system_notice(Content.styled(f"✕ {exc}", f"bold {ACCENT_CORAL}"))
        return
    if target_id is None:
        app.show_system_notice(Content.styled(f"✕ {_('Usage: /task run <id> [-y]')}", f"bold {ACCENT_CORAL}"))
        return
    try:
        variables = parse_var_assignments(var_args)
        _tid, t, rendered_prompt = prepare_task_run(app.repl.task_ctx, target_id, variables)
    except TaskError as exc:
        app.show_system_notice(Content.styled(str(exc), "red"))
        return

    settings = app.repl.runtime.settings
    override_yolo = yolo_requested and not app.repl.runtime.yolo_mode
    restore_settings = apply_task_settings(settings, t)
    reloaded = False

    async def _restore_task_settings() -> None:
        restore_settings()
        if override_yolo:
            app.repl.runtime.yolo_mode = False
        try:
            if reloaded:
                await app.repl.runtime.reload()
        finally:
            app.update_mode_ui()

    app.set_post_stream_cleanup(_restore_task_settings)
    try:
        if override_yolo:
            app.repl.runtime.yolo_mode = True
        await app.repl.runtime.reload()
        reloaded = True
        app.update_mode_ui()
        scroll, agent_msg = app.mount_turn_widgets(cmd_line, scroll)
        await app.run_stream(rendered_prompt, scroll, agent_msg, manage_generation_slot=False)
    finally:
        if not app.is_approval_pending:
            await app.run_post_stream_cleanup()


async def _handle_slash_task(
    app: CommandAppProtocol, cmd: str, cmd_line: str, args: list[str], scroll: ScrollableContainer
) -> bool:
    if cmd != CMD_TASK or not args:
        return False

    sub = args[0].lower()
    if sub == "create":
        await _run_creator_prompt(
            app,
            cmd_line,
            build_task_creator_prompt(args[1:]),
            scroll,
            skill_name="task-creator",
        )
        return True

    if sub == "run":
        await _handle_task_run(app, cmd_line, args[1:], scroll)
        return True

    return False


async def _handle_slash_skill(
    app: CommandAppProtocol, cmd: str, cmd_line: str, args: list[str], scroll: ScrollableContainer
) -> bool:
    if cmd != CMD_SKILL or not args or args[0].lower() != "create":
        return False

    await _run_creator_prompt(
        app,
        cmd_line,
        build_skill_creator_prompt(args[1:]),
        scroll,
        skill_name="skill-creator",
    )
    return True


async def _handle_tui_only_command(app: CommandAppProtocol, cmd_line: str, cmd: str, args: list[str]) -> bool:
    if cmd == CMD_YOLO:
        app.show_system_output(Text.from_markup(app.repl.apply_yolo(args)), title=cmd_line)
        app.update_mode_ui()
        return True
    if cmd == CMD_STEALTH:
        app.show_system_output(Text.from_markup(await app.repl.apply_stealth(args)), title=cmd_line)
        app.update_mode_ui()
        return True
    if cmd == CMD_QUEUE:
        app.show_system_output(Text.from_markup(app.repl.apply_queue(args)), title=cmd_line)
        app.update_queue_ui()
        return True
    return False


async def _execute_repl_command(
    app: CommandAppProtocol,
    cmd_line: str,
    cmd: str,
    args: list[str],
    scroll: ScrollableContainer,
) -> None:
    cmd_console, buf = _make_command_console(app, scroll)
    commands = app.repl.get_commands(console=cmd_console)
    if cmd not in commands:
        app.show_system_notice(Content.styled(f"✕ {_('Unknown command: {cmd}', cmd=cmd)}", f"bold {ACCENT_CORAL}"))
        return

    result = await safe_call(commands[cmd], args, console=cmd_console)
    output = buf.getvalue()
    if output:
        app.show_system_output(Text.from_ansi(output), title=cmd_line)

    if cmd in (CMD_MODEL, CMD_EFFORT, CMD_CONTEXT, CMD_RAG):
        app.refresh_header()
        app.refresh_welcome()
    elif (
        cmd == CMD_SESSION
        and len(args) > 1
        and args[0].lower() == "delete"
        and isinstance(result, str)
        and result == app.repl.runtime.thread_id
    ):
        await _reset_to_new_session(app, scroll)


async def _dispatch_slash_command(
    app: CommandAppProtocol,
    cmd_line: str,
    cmd: str,
    args: list[str],
    scroll: ScrollableContainer,
) -> None:
    if cmd in (CMD_EXIT, CMD_QUIT):
        app.exit()
        return

    if await _handle_tui_only_command(app, cmd_line, cmd, args):
        return

    if await _handle_slash_session(app, cmd, args, scroll):
        return

    if await _handle_slash_task(app, cmd, cmd_line, args, scroll):
        return

    if await _handle_slash_skill(app, cmd, cmd_line, args, scroll):
        return

    await _execute_repl_command(app, cmd_line, cmd, args, scroll)


async def run_slash_command(app: CommandAppProtocol, cmd_line: str) -> None:
    """Execute a user-typed slash command in the TUI.

    Never propagates: a slash command that fails must surface the error in the UI,
    not terminate the app via Textual's default ``exit_on_error`` worker behaviour.
    """
    is_immediate = is_immediate_command(cmd_line)
    if not is_immediate:
        app.set_generating_state(active=True)
    app.reset_cancel_notice()
    try:
        parts = _split_command_line(cmd_line)
        cmd = parts[0].lower()
        args = parts[1:]
        scroll = app.query_one(_CHAT_SCROLL_ID, ScrollableContainer)
        await _dispatch_slash_command(app, cmd_line, cmd, args, scroll)
    except asyncio.CancelledError:
        app.notify_execution_interrupted()
        raise
    # A slash command must never kill the app.
    except Exception as exc:  # noqa: BLE001
        _log.exception("Unhandled error running slash command %r", cmd_line)
        app.show_system_notice(Content.styled(f"✕ {_('Command failed: {exc}', exc=exc)}", f"bold {ACCENT_CORAL}"))
    finally:
        # Only non-immediate commands claim the generation slot via _start_slash.
        if not is_immediate:
            app.set_generating_state(active=False)
            if not app.is_approval_pending:
                app.process_next_in_queue()
