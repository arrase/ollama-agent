"""Main Textual application representing the agent's interactive TUI."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

from langgraph.types import Command
from rich.markup import escape
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import BindingType
from textual.containers import Container, Horizontal, ScrollableContainer
from textual.screen import Screen
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option
from textual.worker import Worker

from ...i18n import _
from ...streaming import parse_interrupts, stream_agent_events
from ..clipboard import ClipboardError, copy_to_system_clipboard, get_system_clipboard
from .commands import _CHAT_SCROLL_ID, _is_immediate_command, run_slash_command
from .completion import (
    NO_ARG_COMMANDS,
    file_completions,
    slash_completions,
)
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
# @-mention regex: matches @"quoted", @'quoted', or @bare at word boundaries.
_AT_MENTION_RE = re.compile(r"""(?:^|[\s\(\[\{<])@(?:"([^"]*)|'([^']*)|([^\s"'\(\[\{<>,;]*))$""")
_AUTOCOMPLETE_LIST_ID = "#autocomplete-list"


class OllamaAgentApp(App[None]):
    """Main Textual Application representing the Agent's interactive TUI."""

    BINDINGS: ClassVar[list[BindingType]] = [
        ("escape", "cancel_generation", _("Interrupt")),
        ("ctrl+c", "cancel_or_quit", _("Interrupt/Quit")),
        ("super+c", "copy_selection", _("Copy")),
        ("ctrl+shift+c", "copy_selection", _("Copy")),
        ("ctrl+insert", "copy_selection", _("Copy")),
    ]

    CSS_PATH = Path(__file__).parent / "repl.tcss"

    _is_generating: bool
    _is_approval_pending: bool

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

        if self._prompt_queue:
            self._prompt_queue.clear()
            self._update_queue_ui()
            self.show_system_notice(f"[bold {ACCENT_CORAL}]🛑 {_('Prompt queue cleared.')}[/bold {ACCENT_CORAL}]")
        if self._is_generating and self._current_worker is not None:
            self._current_worker.cancel()
        elif self._is_approval_pending:
            self.query_one(ApprovalPanel).cancel()

    def action_cancel_or_quit(self) -> None:
        if self._is_generating or self._is_approval_pending or self._prompt_queue:
            self.action_cancel_generation()
        else:
            self.exit()

    def action_copy_selection(self) -> None:
        selected_text = self.screen.get_selected_text()
        if selected_text:
            self.copy_to_clipboard(selected_text)

    def copy_to_clipboard(self, text: str) -> None:
        super().copy_to_clipboard(text)
        try:
            copy_to_system_clipboard(text)
        except ClipboardError as exc:
            self.notify(_("Failed to copy to system clipboard: {exc}", exc=exc), severity="warning")

    @property
    def clipboard(self) -> str:
        try:
            sys_clip = get_system_clipboard()
        except ClipboardError:
            return super().clipboard
        if sys_clip:
            return sys_clip
        return super().clipboard

    def on_text_selected(self, _event: events.TextSelected) -> None:
        self.action_copy_selection()

    def get_default_screen(self) -> Screen[None]:
        return MainScreen(id="_default")

    def __init__(self, repl: Any) -> None:
        super().__init__()
        self.repl = repl
        self.repl.app = self
        self._is_generating = False
        self._is_approval_pending = False
        self._prompt_queue: deque[str] = deque()
        self._current_worker: Worker[Any] | None = None
        self._post_stream_cleanup: Callable[[], Awaitable[None]] | None = None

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

    def show_system_output(self, content: str | Text, title: str | None = None) -> None:
        self.query_one(SystemOutputWidget).show_output(content, title=title)

    def show_system_notice(self, notice: str | Text) -> None:
        self.query_one(SystemOutputWidget).show_notice(notice)

    def clear_system_output(self) -> None:
        self.query_one(SystemOutputWidget).clear_output()

    def on_mount(self) -> None:
        self.query_one(ReplInput).focus()
        self.sync_welcome(show=True)
        self.update_mode_ui()
        # exit_on_error=False: a startup failure must be reported in the UI, not crash the app.
        self.run_worker(self._warmup_agent(), group="warmup", exit_on_error=False)

    async def _warmup_agent(self) -> None:
        try:
            await self.repl.runtime._ensure_graph()
        except asyncio.CancelledError:
            raise
        # Startup failures are reported in the TUI instead of killing it.
        except Exception as exc:  # noqa: BLE001
            _log.exception("Agent warmup failed")
            notice = escape(_("Agent startup failed: {exc}", exc=exc))
            self.show_system_notice(f"[bold {ACCENT_CORAL}]✕ {notice}[/bold {ACCENT_CORAL}]")
            return
        self.query_one(AgentHeader).update_header()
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

        self.query_one(AgentHeader).update_header()
        self.refresh_welcome()

    def _update_queue_ui(self) -> None:
        footer = self.query_one(AgentFooter)
        footer.set_queued_count(len(self._prompt_queue))
        self.query_one(PromptQueueWidget).update_queue(self._prompt_queue)

    # ── Input events ──────────────────────────────────────────────────────

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "repl-input":
            self.update_autocomplete(event.text_area.text)

    def on_repl_input_submitted(self, event: ReplInput.Submitted) -> None:
        val = event.value.strip()
        if not val:
            return
        self.clear_system_output()
        event.input.text = ""
        event.input.add_history_entry(val)

        if _is_immediate_command(val):
            worker = self.run_worker(run_slash_command(self, val))
            if not self._is_generating:
                self._current_worker = worker
            return

        if self._is_generating or self._is_approval_pending:
            self._prompt_queue.append(val)
            self._update_queue_ui()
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
        if not _is_immediate_command(cmd_line):
            self._is_generating = True
            self.query_one(AgentFooter).set_generating(True)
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
        self._deferred_scroll()
        return scroll, agent_msg

    def _start_stream(self, prompt: str) -> None:
        """Mount the prompt widgets and schedule a streaming worker (see _start_slash)."""
        scroll, agent_msg = self.mount_turn_widgets(prompt)
        self._is_generating = True
        self.query_one(AgentFooter).set_generating(True)
        self._current_worker = self.run_worker(self._run_stream(prompt, scroll, agent_msg))

    def _process_next_in_queue(self) -> None:
        if not self._prompt_queue or self._is_generating or self._is_approval_pending:
            return
        item = self._prompt_queue.popleft()
        self._update_queue_ui()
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

    def update_autocomplete(self, text: str) -> None:
        autolist = self.query_one(_AUTOCOMPLETE_LIST_ID, OptionList)

        # 1. File completions via @-mention
        match = _AT_MENTION_RE.search(text)
        if match:
            token = match.group(1) or match.group(2) or match.group(3) or ""
            items = list(
                file_completions(
                    token,
                    max_completions=self.repl.runtime.settings.mentions.max_completions,
                )
            )
            if items:
                autolist.clear_options()
                for insert_val, display_markup in items:
                    autolist.add_option(Option(prompt=display_markup, id=insert_val))
                autolist.display = True
                autolist.highlighted = 0
                return

        # 2. Slash command completions
        if text.startswith("/") and text not in NO_ARG_COMMANDS:
            items = slash_completions(text, self.repl, self._prompt_queue)
            if items:
                autolist.clear_options()
                for insert_val, display_text in items:
                    autolist.add_option(Option(prompt=display_text, id=insert_val))
                autolist.display = True
                autolist.highlighted = 0
                return

        self.hide_autocomplete()

    def accept_completion(self, option_index: int) -> None:
        autolist = self.query_one(_AUTOCOMPLETE_LIST_ID, OptionList)
        opt = autolist.get_option_at_index(option_index)
        if not opt or not opt.id:
            return

        inp = self.query_one(ReplInput)
        text = inp.text

        match = _AT_MENTION_RE.search(text)
        if match:
            # File mention completion
            start = match.start()
            # Preserve character before @ if it was part of boundary match
            prefix_char = text[start] if text[start] != "@" else ""
            before = text[:start] + prefix_char + "@"
            quote = '"' if " " in opt.id else ""
            inp.text = before + quote + opt.id + quote + " "
        else:
            # Slash command completion
            trailing = "" if opt.id in NO_ARG_COMMANDS else " "
            inp.text = opt.id + trailing

        inp.action_cursor_line_end()
        self.hide_autocomplete()

    # ── Deferred scroll helper ────────────────────────────────────────────

    def _deferred_scroll(self) -> None:
        """Schedule a scroll-to-end after the next layout refresh."""
        scroll = self.query_one(_CHAT_SCROLL_ID)
        self.call_after_refresh(scroll.scroll_end, animate=False)

    # ── Streaming chat ────────────────────────────────────────────────────

    async def _run_post_stream_cleanup(self) -> None:
        if self._post_stream_cleanup is not None:
            cleanup = self._post_stream_cleanup
            self._post_stream_cleanup = None
            await cleanup()

    def _clear_approval_state(self) -> None:
        self._is_approval_pending = False
        self.query_one(AgentFooter).set_approval(False)

    async def cancel_approval(self) -> None:
        self._clear_approval_state()
        self.show_system_notice(f"[bold {ACCENT_CORAL}]🛑 {_('Approval cancelled.')}[/bold {ACCENT_CORAL}]")
        self.query_one(ReplInput).focus()
        await self._run_post_stream_cleanup()
        self.query_one(AgentHeader).update_header()
        self._process_next_in_queue()

    def show_approval_panel(
        self,
        interrupt_event: dict[str, Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None:
        groups = parse_interrupts(interrupt_event)
        if not groups:
            return
        self.query_one(ApprovalPanel).start(groups, scroll=scroll, agent_msg=agent_msg)

    async def _handle_approval_decision(
        self,
        resume_map: dict[str, Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
    ) -> None:
        self._clear_approval_state()
        command: Command[Any] = Command(resume=resume_map)
        await self._run_stream(command, scroll, agent_msg)

    async def _run_stream(
        self,
        prompt: str | Command[Any],
        scroll: ScrollableContainer,
        agent_msg: AgentResponse,
        *,
        pinned_skills: Sequence[str] = (),
    ) -> None:
        """Stream one agent turn, reporting failures in the message widget.

        A run that raises must not propagate: ``run_worker`` defaults to
        ``exit_on_error=True``, which turns any exception into a fatal app crash.
        """
        self._is_generating = True
        self.query_one(AgentFooter).set_generating(True)
        renderer = _TUIStreamingRenderer(self, scroll, agent_msg)
        try:
            try:
                await stream_agent_events(self.repl.runtime, prompt, renderer, pinned_skills=pinned_skills)
            except asyncio.CancelledError:
                self.show_system_notice(
                    f"[bold {ACCENT_CORAL}]🛑 {_('Execution interrupted by user.')}[/bold {ACCENT_CORAL}]"
                )
                if self._prompt_queue:
                    self._prompt_queue.clear()
                    self._update_queue_ui()
                raise
            # Surface the failure in the transcript and keep the app alive.
            except Exception as exc:  # noqa: BLE001
                _log.exception("Agent run failed")
                agent_msg.add_error(_("Run failed: {exc}", exc=exc))
                self.query_one(ReplInput).focus()
                return

            if renderer.last_interrupt is not None:
                self.show_approval_panel(renderer.last_interrupt, scroll, agent_msg)
                self._deferred_scroll()
            else:
                self.query_one(ReplInput).focus()
        finally:
            try:
                if not self._is_approval_pending:
                    await self._run_post_stream_cleanup()
            finally:
                self._is_generating = False
                self.query_one(AgentFooter).set_generating(False)
                self.query_one(AgentHeader).update_header()
                if not self._is_approval_pending:
                    self._process_next_in_queue()
