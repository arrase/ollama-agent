"""Main Textual application representing the agent's interactive TUI."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import BindingsMap
from textual.containers import Container, Horizontal, ScrollableContainer
from textual.content import Content
from textual.screen import Screen
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option
from textual.worker import Worker

from ...i18n import _
from ...streaming import parse_interrupts, stream_agent_events
from ..clipboard import ClipboardError, copy_to_system_clipboard_async, get_system_clipboard
from ..commands.registry import NO_ARG_COMMANDS, is_immediate_command
from .commands import _CHAT_SCROLL_ID, run_slash_command
from .completion import AT_MENTION_RE, file_completions, slash_completions
from .protocols import REPLProtocol
from .renderer import _TUIStreamingRenderer
from .screens import MainScreen
from .theme import ACCENT_AMBER, ACCENT_CORAL, ACCENT_SKY, ACCENT_STEALTH
from .widgets import (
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

_log = logging.getLogger(__name__)
_AUTOCOMPLETE_LIST_ID = "#autocomplete-list"
_MENTION_QUOTE_CHARS: frozenset[str] = frozenset(" \t\n()[]{}<>,;'\"")


def _build_mention_completion(text: str, match: re.Match[str], option_id: str) -> tuple[str, bool]:
    start = match.start()
    prefix_char = "" if text[start] == "@" else text[start]
    is_dir = option_id.endswith("/")
    before = f"{text[:start]}{prefix_char}@"
    if any(ch in _MENTION_QUOTE_CHARS for ch in option_id):
        replacement = f'"{option_id}' if is_dir else f'"{option_id}" '
        return before + replacement, is_dir
    replacement = option_id if is_dir else f"{option_id} "
    return before + replacement, is_dir


class OllamaAgentApp(App[None]):
    """Main Textual Application representing the Agent's interactive TUI."""

    CSS_PATH = Path(__file__).parent / "repl.tcss"

    def __init__(self, repl: REPLProtocol) -> None:
        super().__init__()
        custom = BindingsMap(
            [
                ("escape", "cancel_generation", _("Interrupt")),
                ("ctrl+c", "cancel_or_quit", _("Interrupt/Quit")),
                ("super+c", "copy_selection", _("Copy")),
                ("ctrl+shift+c", "copy_selection", _("Copy")),
                ("ctrl+insert", "copy_selection", _("Copy")),
            ]
        )
        self._bindings = BindingsMap.from_keys({**self._bindings.key_to_bindings, **custom.key_to_bindings})
        self.repl = repl
        self.repl.app = self
        self._is_generating = False
        self._is_approval_pending = False
        self._prompt_queue: deque[str] = deque()
        self._current_worker: Worker[Any] | None = None
        self._post_stream_cleanup: Callable[[], Awaitable[None]] | None = None
        self._cleared_queue_on_cancel = False
        self._cancel_notice_shown = False

    @property
    def prompt_queue(self) -> deque[str]:
        """Return the active FIFO queue of pending prompts and slash commands."""
        return self._prompt_queue

    @property
    def is_approval_pending(self) -> bool:
        """Return True while waiting for an HITL approval response or cancellation cleanup."""
        return self._is_approval_pending

    def _has_running_worker(self) -> bool:
        worker = self._current_worker
        return worker is not None and (self._is_generating or worker.is_running)

    def set_generating_state(self, *, active: bool) -> None:
        """Update generation state and synchronize the footer indicator."""
        self._is_generating = active
        self.query_one(AgentFooter).set_generating(active)

    def reset_cancel_notice(self) -> None:
        """Reset per-run cancellation notice deduplication state."""
        self._cancel_notice_shown = False
        self._cleared_queue_on_cancel = False

    def notify_execution_interrupted(self) -> None:
        """Display the interruption notice once, preserving queue-cleared context if applicable."""
        if self._cancel_notice_shown:
            return
        self._cancel_notice_shown = True
        queue_cleared = self._cleared_queue_on_cancel
        self._cleared_queue_on_cancel = False
        if self._prompt_queue:
            self._prompt_queue.clear()
            self.update_queue_ui()
            queue_cleared = True
        interrupted = _("Execution interrupted by user.")
        msg = f"{interrupted} {_('Prompt queue cleared.')}" if queue_cleared else interrupted
        self.show_system_notice(Content.styled(f"🛑 {msg}", f"bold {ACCENT_CORAL}"))

    def action_cancel_generation(self) -> None:
        if self._is_approval_pending:
            panel = self.query_one(ApprovalPanel)
            if panel.in_subview:
                panel.handle_escape()
                return

        sys_out = self.query_one(SystemOutputWidget)
        if sys_out.display:
            self.clear_system_output()
            return

        worker_running = self._has_running_worker()
        if self._prompt_queue:
            self._prompt_queue.clear()
            self.update_queue_ui()
            self.show_system_notice(Content.styled(f"🛑 {_('Prompt queue cleared.')}", f"bold {ACCENT_CORAL}"))
            if worker_running:
                self._cleared_queue_on_cancel = True

        if worker_running and self._current_worker is not None:
            self._current_worker.cancel()
        elif self._is_approval_pending:
            self.query_one(ApprovalPanel).cancel()

    def action_cancel_or_quit(self) -> None:
        if self._is_generating or self._is_approval_pending or self._prompt_queue or self._has_running_worker():
            self.action_cancel_generation()
        else:
            self.exit()

    def action_copy_selection(self) -> None:
        selected_text = self.screen.get_selected_text()
        if selected_text:
            self.copy_to_clipboard(selected_text, notify_on_error=True)

    def copy_to_clipboard(self, text: str, *, notify_on_error: bool = True) -> None:
        super().copy_to_clipboard(text)
        self.run_worker(
            self._copy_to_system_clipboard(text, notify_on_error=notify_on_error),
            group="clipboard",
            exclusive=True,
            exit_on_error=False,
        )

    async def _copy_to_system_clipboard(self, text: str, *, notify_on_error: bool) -> None:
        try:
            await copy_to_system_clipboard_async(text)
        except ClipboardError as exc:
            if notify_on_error:
                self.notify(_("Failed to copy to system clipboard: {exc}", exc=exc), severity="warning")
            else:
                _log.debug("System clipboard copy unavailable after OSC 52: %s", exc)

    @property
    def clipboard(self) -> str:
        try:
            return get_system_clipboard()
        except ClipboardError:
            return super().clipboard

    def on_text_selected(self, _event: events.TextSelected) -> None:
        selected_text = self.screen.get_selected_text()
        if selected_text:
            self.copy_to_clipboard(selected_text, notify_on_error=False)

    def get_default_screen(self) -> Screen[None]:
        return MainScreen(id="_default")

    def compose(self) -> ComposeResult:
        yield AgentHeader(self.repl)
        yield WelcomeBanner(self.repl, id="welcome-banner")
        yield ScrollableContainer(id=_CHAT_SCROLL_ID.lstrip("#"))
        yield OptionList(id=_AUTOCOMPLETE_LIST_ID.lstrip("#"))
        yield PromptQueueWidget(id="prompt-queue")
        yield SystemOutputWidget(id="system-output")
        yield ApprovalPanel(id="approval-panel")
        with Container(id="input-container"), Horizontal(id="input-bar"):
            yield Static("❯ ", id="prompt-char")
            yield ReplInput(id="repl-input")
        yield AgentFooter()

    def sync_welcome(self, *, show: bool) -> None:
        welcome = self.query_one(WelcomeBanner)
        scroll = self.query_one(_CHAT_SCROLL_ID, ScrollableContainer)
        welcome.display = show
        scroll.display = not show
        if show:
            welcome.update_welcome()

    def refresh_welcome(self) -> None:
        welcome = self.query_one(WelcomeBanner)
        if welcome.display:
            welcome.update_welcome()

    def refresh_header(self) -> None:
        self.query_one(AgentHeader).update_header()

    def show_system_output(self, content: str | Text | Content, title: str | None = None) -> None:
        self.query_one(SystemOutputWidget).show_output(content, title=title)

    def show_system_notice(self, notice: str | Text | Content) -> None:
        self.query_one(SystemOutputWidget).show_notice(notice)

    def clear_system_output(self) -> None:
        self.query_one(SystemOutputWidget).clear_output()

    def on_mount(self) -> None:
        self.query_one(ReplInput).focus()
        self.sync_welcome(show=True)
        self.update_mode_ui()
        if warning := self.repl.active_rag_warning:
            self.show_system_notice(Content.styled(f"⚠ {warning}", f"bold {ACCENT_AMBER}"))
        # exit_on_error=False: a startup failure must be reported in the UI, not crash the app.
        self.run_worker(self._warmup_agent(), group="warmup", exit_on_error=False)

    async def _warmup_agent(self) -> None:
        try:
            await self.repl.runtime.ensure_graph()
        # Startup failures are reported in the TUI instead of killing it.
        except Exception as exc:  # noqa: BLE001
            _log.exception("Agent warmup failed")
            self.show_system_notice(
                Content.styled(f"✕ {_('Agent startup failed: {exc}', exc=exc)}", f"bold {ACCENT_CORAL}")
            )
            return
        self.refresh_header()
        self.refresh_welcome()

    def update_mode_ui(self) -> None:
        prompt_char = self.query_one("#prompt-char")
        input_container = self.query_one("#input-container")
        yolo = self.repl.runtime.yolo_mode
        stealth = self.repl.runtime.stealth_mode

        input_container.set_class(yolo, "yolo-mode")
        input_container.set_class(stealth, "stealth-mode")

        if yolo and stealth:
            prompt_char.styles.color = ACCENT_AMBER
        elif yolo:
            prompt_char.styles.color = ACCENT_CORAL
        elif stealth:
            prompt_char.styles.color = ACCENT_STEALTH
        else:
            prompt_char.styles.color = ACCENT_SKY

        self.refresh_header()

    def update_queue_ui(self) -> None:
        footer = self.query_one(AgentFooter)
        footer.set_queued_count(len(self._prompt_queue))
        self.query_one(PromptQueueWidget).update_queue(self._prompt_queue)

    # ── Input events ──────────────────────────────────────────────────────

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "repl-input":
            self.update_autocomplete(event.text_area.text)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != _AUTOCOMPLETE_LIST_ID.lstrip("#"):
            return
        event.stop()
        self.accept_completion(event.option_index)
        self.query_one(ReplInput).focus()

    def on_repl_input_submitted(self, event: ReplInput.Submitted) -> None:
        val = event.value.strip()
        if not val:
            return
        self.clear_system_output()
        event.input.text = ""
        event.input.add_history_entry(val)

        if is_immediate_command(val):
            worker = self.run_worker(run_slash_command(self, val))
            if not self._is_generating and not self._has_running_worker():
                self._current_worker = worker
            return

        if self._is_generating or self._is_approval_pending:
            self._prompt_queue.append(val)
            self.update_queue_ui()
            return

        if val.startswith("/"):
            self._start_slash(val)
        else:
            self._start_stream(val)

    def _start_slash(self, cmd_line: str) -> None:
        """Schedule a slash-command worker, claiming the generation slot first.

        ``_is_generating`` is flipped here rather than inside the coroutine because
        ``run_worker`` only creates the task: until it is first scheduled the flag
        would still read ``False`` and a second Enter could start a parallel run.
        """
        if not is_immediate_command(cmd_line):
            self.set_generating_state(active=True)
        self._current_worker = self.run_worker(run_slash_command(self, cmd_line))

    def mount_turn_widgets(
        self, user_text: str, scroll: ScrollableContainer | None = None
    ) -> tuple[ScrollableContainer, AgentResponse]:
        if scroll is None:
            scroll = self.query_one(_CHAT_SCROLL_ID, ScrollableContainer)
        self.sync_welcome(show=False)
        scroll.mount(UserMessage(user_text))
        agent_msg = AgentResponse()
        scroll.mount(agent_msg)
        self.deferred_scroll()
        return scroll, agent_msg

    def _start_stream(self, prompt: str) -> None:
        """Mount the prompt widgets and schedule a streaming worker (see _start_slash)."""
        scroll, agent_msg = self.mount_turn_widgets(prompt)
        self.set_generating_state(active=True)
        self._current_worker = self.run_worker(self.run_stream(prompt, scroll, agent_msg))

    def process_next_in_queue(self) -> None:
        if not self._prompt_queue or self._is_generating or self._is_approval_pending:
            return
        item = self._prompt_queue.popleft()
        self.update_queue_ui()
        if item.startswith("/"):
            self._start_slash(item)
        else:
            self._start_stream(item)

    # ── Autocomplete ──────────────────────────────────────────────────────

    def hide_autocomplete(self) -> None:
        autolist = self.query_one(_AUTOCOMPLETE_LIST_ID, OptionList)
        autolist.clear_options()
        autolist.display = False
        autolist.highlighted = None

    def _schedule_autocomplete_refresh(self) -> None:
        if not self.is_running:
            return
        try:
            self.call_from_thread(self._refresh_autocomplete_from_input)
        except RuntimeError:
            _log.debug("Skipped autocomplete refresh after app shutdown")

    def _refresh_autocomplete_from_input(self) -> None:
        if self.is_running:
            self.update_autocomplete(self.query_one(ReplInput).text)

    def update_autocomplete(self, text: str) -> None:
        items: list[tuple[str, Text]] = []
        if match := AT_MENTION_RE.search(text):
            token = match.group(1) or match.group(2) or match.group(3) or ""
            items = list(
                file_completions(
                    token,
                    max_completions=self.repl.runtime.settings.mentions.max_completions,
                )
            )
        if not items and text.startswith("/") and text not in NO_ARG_COMMANDS:
            items = slash_completions(
                text,
                self.repl,
                self._prompt_queue,
                on_models_loaded=self._schedule_autocomplete_refresh,
            )

        if not items:
            self.hide_autocomplete()
            return

        autolist = self.query_one(_AUTOCOMPLETE_LIST_ID, OptionList)
        autolist.clear_options()
        for insert_val, display in items:
            autolist.add_option(Option(prompt=display, id=insert_val))
        autolist.display = True
        autolist.highlighted = 0

    def accept_completion(self, option_index: int) -> None:
        autolist = self.query_one(_AUTOCOMPLETE_LIST_ID, OptionList)
        opt = autolist.get_option_at_index(option_index)
        if not opt.id:
            return

        inp = self.query_one(ReplInput)
        is_dir = False
        if match := AT_MENTION_RE.search(inp.text):
            inp.text, is_dir = _build_mention_completion(inp.text, match, opt.id)
        else:
            trailing = "" if opt.id in NO_ARG_COMMANDS else " "
            inp.text = opt.id + trailing

        inp.move_cursor_to_end()
        if is_dir:
            self.update_autocomplete(inp.text)
        else:
            self.hide_autocomplete()

    # ── Deferred scroll helper ────────────────────────────────────────────

    def deferred_scroll(self) -> None:
        """Schedule a scroll-to-end after the next layout refresh."""
        scroll = self.query_one(_CHAT_SCROLL_ID)
        self.call_after_refresh(scroll.scroll_end, animate=False)

    # ── Streaming chat & HITL approval ────────────────────────────────────

    def set_post_stream_cleanup(self, cleanup: Callable[[], Awaitable[None]]) -> None:
        self._post_stream_cleanup = cleanup

    async def run_post_stream_cleanup(self) -> None:
        if self._post_stream_cleanup is not None:
            cleanup = self._post_stream_cleanup
            self._post_stream_cleanup = None
            try:
                await cleanup()
            # Cleanup failures must be reported in the UI instead of crashing the worker.
            except Exception as exc:  # noqa: BLE001
                _log.exception("Post-stream cleanup failed")
                self.show_system_notice(
                    Content.styled(f"✕ {_('Cleanup failed: {exc}', exc=exc)}", f"bold {ACCENT_CORAL}")
                )

    def _clear_approval_state(self) -> None:
        self._is_approval_pending = False
        self.query_one(AgentFooter).set_approval(False)

    def dismiss_approval(self) -> None:
        """Silently dismiss any active approval panel and clear pending approval state."""
        self.query_one(ApprovalPanel).dismiss()
        self._clear_approval_state()

    async def cancel_approval(self) -> None:
        self.show_system_notice(Content.styled(f"🛑 {_('Approval cancelled.')}", f"bold {ACCENT_CORAL}"))
        try:
            await self.run_post_stream_cleanup()
        finally:
            self._clear_approval_state()
            self.refresh_header()
            self.query_one(ReplInput).focus()
            self.process_next_in_queue()

    def show_approval_panel(
        self,
        interrupt_event: dict[str, Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None:
        groups = parse_interrupts(interrupt_event)
        if not groups:
            return
        panel = self.query_one(ApprovalPanel)
        started = panel.start(groups, scroll=scroll, agent_msg=agent_msg)
        if started:
            self._is_approval_pending = True
            mode, allowed = panel.footer_state
            self.query_one(AgentFooter).set_approval(True, mode=mode, allowed=allowed)
        else:
            self._clear_approval_state()
            self.query_one(ReplInput).focus()

    def on_approval_panel_footer_changed(self, event: ApprovalPanel.FooterChanged) -> None:
        self._is_approval_pending = True
        self.query_one(AgentFooter).set_approval(True, mode=event.mode, allowed=event.allowed)

    def on_approval_panel_dismissed(self, _event: ApprovalPanel.Dismissed) -> None:
        self._clear_approval_state()

    def on_approval_panel_cancelled(self, _event: ApprovalPanel.Cancelled) -> None:
        if self._prompt_queue:
            self._prompt_queue.clear()
            self.update_queue_ui()
        self._current_worker = self.run_worker(self.cancel_approval())

    def on_approval_panel_submitted(self, event: ApprovalPanel.Submitted) -> None:
        self._clear_approval_state()
        self.query_one(ReplInput).focus()
        if event.auto_approved_tools:
            self.repl.runtime.auto_approved_tools.update(event.auto_approved_tools)
        self.set_generating_state(active=True)
        self._current_worker = self.run_worker(
            self._handle_approval_decision(event.resume_map, event.scroll, event.agent_msg)
        )

    async def _handle_approval_decision(
        self,
        resume_map: dict[str, Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None:
        self._clear_approval_state()
        command: Command[Any] = Command(resume=resume_map)
        await self.run_stream(command, scroll, agent_msg)

    async def run_stream(
        self,
        prompt: str | Command[Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
        *,
        pinned_skills: Sequence[str] = (),
        manage_generation_slot: bool = True,
    ) -> None:
        """Stream one agent turn, reporting failures in the message widget.

        A run that raises must not propagate: ``run_worker`` defaults to
        ``exit_on_error=True``, which turns any exception into a fatal app crash.
        """
        if manage_generation_slot:
            self.set_generating_state(active=True)
            self.reset_cancel_notice()
        renderer = _TUIStreamingRenderer(self, scroll, agent_msg)
        try:
            try:
                await stream_agent_events(self.repl.runtime, prompt, renderer, pinned_skills=pinned_skills)
            except asyncio.CancelledError:
                self.notify_execution_interrupted()
                self.query_one(ReplInput).focus()
                raise
            # Surface the failure in the transcript and keep the app alive.
            except Exception as exc:  # noqa: BLE001
                _log.exception("Agent run failed")
                agent_msg.add_error(_("Run failed: {exc}", exc=exc))
                self.query_one(ReplInput).focus()
                return

            if renderer.last_interrupt is not None:
                self.show_approval_panel(renderer.last_interrupt, scroll, agent_msg)
                self.deferred_scroll()
            else:
                self.query_one(ReplInput).focus()
        finally:
            renderer.close()
            try:
                if manage_generation_slot and not self._is_approval_pending:
                    await self.run_post_stream_cleanup()
            finally:
                self.refresh_header()
                if manage_generation_slot:
                    self.set_generating_state(active=False)
                    if not self._is_approval_pending:
                        self.process_next_in_queue()
